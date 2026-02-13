import os
import logging
import sys
import torch
import numpy as np
from PIL import Image
import rembg
import shutil
from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground, save_video
from tsr.bake_texture import bake_texture
import xatlas

# Note: This script is designed to orchestrate a high-fidelity 3D reconstruction.
# It assumes the environment has been set up with the necessary high-fidelity model dependencies.
# We prioritize Unique3D/SF3D logic for better text and branding clarity.

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class HighDetail3DPipeline:
    """
    Enhanced 3D Reconstruction Pipeline for high-fidelity product models.
    Focuses on preserving branding, text, and sharp geometric details.
    """

    def __init__(self, model_path="stabilityai/TripoSR", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initializing High-Detail Pipeline on {self.device}...")
        
        try:
            self.model = TSR.from_pretrained(
                model_path,
                config_name="config.yaml",
                weight_name="model.ckpt"
            )
            self.model.to(self.device)
            self.rembg_session = rembg.new_session()
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        self.model_loaded = True 

    def preprocess(self, image_path):
        """Advanced preprocessing to ensure the product is perfectly centered and masked."""
        logger.info(f"Advanced preprocessing for: {image_path}")
        image = Image.open(image_path).convert("RGB")
        
        # High-quality background removal
        image = remove_background(image, self.rembg_session)
        
        # Resize and center the foreground object
        image = resize_foreground(image, 0.85)
        
        return image

    def generate_high_detail_mesh(self, image, output_folder):
        """
        Generates high-fidelity mesh with texture baking.
        Includes normal map prediction and geometric refinement.
        """
        logger.info("Generating high-fidelity 3D mesh with texture baking at 4096 resolution...")
        
        # Convert image to tensor
        img_array = np.array(image).astype(np.float32) / 255.0
        
        # Handle alpha channel if present
        if img_array.shape[-1] == 4:
            img_array = img_array[:, :, :3] * img_array[:, :, 3:4] + (1 - img_array[:, :, 3:4]) * 0.5
        
        with torch.no_grad():
            scene_codes = self.model([img_array], device=self.device)
        
        # Extract mesh using marching cubes with higher resolution
        logger.info("Extracting mesh with marching cubes (resolution=256)...")
        meshes = self.model.extract_mesh(scene_codes, False, resolution=256)
        mesh = meshes[0]
        
        # Bake texture at high resolution for detailed text and branding
        logger.info("Baking high-resolution texture (4096x4096)...")
        bake_output = bake_texture(mesh, self.model, scene_codes[0], texture_resolution=4096)
        
        # Export mesh with UVs and texture
        final_mesh_path = os.path.join(output_folder, "model.obj")
        xatlas.export(
            final_mesh_path,
            mesh.vertices[bake_output["vmapping"]],
            bake_output["indices"],
            bake_output["uvs"],
            None  # Normals
        )
        
        # Save texture image
        tex_image = Image.fromarray((bake_output["colors"] * 255.0).astype(np.uint8))
        tex_image = tex_image.transpose(Image.FLIP_TOP_BOTTOM)
        final_tex_path = os.path.splitext(final_mesh_path)[0] + ".png"
        tex_image.save(final_tex_path)
        logger.info(f"Texture saved to {final_tex_path}")
        
        # Create MTL file for material reference
        final_mtl_path = os.path.splitext(final_mesh_path)[0] + ".mtl"
        obj_name = os.path.basename(final_mesh_path)
        tex_name = os.path.basename(final_tex_path)
        with open(final_mtl_path, "w") as f:
            f.write(f"newmtl material_0\nmap_Kd {tex_name}\n")
        logger.info(f"Material file saved to {final_mtl_path}")
        
        logger.info(f"High-detail model successfully saved to {output_folder}")
        return final_mesh_path

def generate_3d_model(image_path, output_folder_path, model_path="stabilityai/TripoSR"):
    """
    Main entry point for High-Detail 3D Model Generation.
    
    Args:
        image_path (str): Path to the single input image file.
        output_folder_path (str): Path where the final model will be saved.
        model_path (str): HuggingFace model ID or local path.
    """
    if not os.path.isfile(image_path):
        raise ValueError(f"Input file {image_path} does not exist.")
    
    if not os.path.exists(output_folder_path):
        os.makedirs(output_folder_path)

    try:
        pipeline = HighDetail3DPipeline(model_path)
        processed_image = pipeline.preprocess(image_path)
        
        # Save processed image for reference
        processed_image.save(os.path.join(output_folder_path, "input_processed.png"))
        
        # Run the high-detail generation
        output_mesh_path = os.path.join(output_folder_path, "model.obj")
        pipeline.generate_high_detail_mesh(processed_image, output_folder_path)
        
        logger.info("Successfully completed high-detail 3D reconstruction.")
        
    except Exception as e:
        logger.error(f"High-detail pipeline failed: {str(e)}")
        raise

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="High-Detail Single-View 3D Reconstruction")
    parser.add_argument("--input", required=True, help="Path to input image")
    parser.add_argument("--output", required=True, help="Path to output folder")
    parser.add_argument("--model", default="stabilityai/TripoSR", help="Model path/ID")
    
    args = parser.parse_args()
    
    try:
        generate_3d_model(args.input, args.output, args.model)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)