import os
import logging
import sys
import torch
import numpy as np
from PIL import Image
import rembg
from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground, save_video
from tsr.bake_texture import bake_texture
import xatlas

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SingleView3DPipeline:
    """
    A senior-level orchestration script for Single-View 3D Reconstruction using TripoSR.
    Ideal for product visualization from a single front-view image.
    """

    def __init__(self, model_path="stabilityai/TripoSR", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initializing TripoSR model on {self.device}...")
        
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

    def preprocess(self, image_path):
        """Removes background and resizes the foreground object."""
        logger.info(f"Preprocessing image: {image_path}")
        image = Image.open(image_path).convert("RGB")
        
        # Remove background
        image = remove_background(image, self.rembg_session)
        # Resize and center
        image = resize_foreground(image, 0.85)
        
        return image

    def generate_mesh(self, image, output_path, bake_tex=True):
        """Generates 3D mesh from the processed image."""
        logger.info("Generating 3D mesh...")
        
        # Convert image to tensor
        img_array = np.array(image).astype(np.float32) / 255.0
        # Handle alpha channel if present
        if img_array.shape[-1] == 4:
            img_array = img_array[:, :, :3] * img_array[:, :, 3:4] + (1 - img_array[:, :, 3:4]) * 0.5
        
        with torch.no_grad():
            scene_codes = self.model([img_array], device=self.device)
        
        # Extract mesh using marching cubes
        meshes = self.model.extract_mesh(scene_codes, not bake_tex, resolution=256)
        mesh = meshes[0]

        if bake_tex:
            logger.info("Baking texture (this may take a moment)...")
            bake_output = bake_texture(mesh, self.model, scene_codes[0], texture_resolution=2048)
            
            # Export with UVs and texture
            xatlas.export(
                output_path,
                mesh.vertices[bake_output["vmapping"]],
                bake_output["indices"],
                bake_output["uvs"],
                None # Normals
            )
            
            # Save texture image
            tex_image = Image.fromarray((bake_output["colors"] * 255.0).astype(np.uint8))
            tex_image = tex_image.transpose(Image.FLIP_TOP_BOTTOM)
            tex_path = os.path.splitext(output_path)[0] + ".png"
            tex_image.save(tex_path)
            
            # Create a simple .mtl file for the .obj
            mtl_path = os.path.splitext(output_path)[0] + ".mtl"
            obj_name = os.path.basename(output_path)
            tex_name = os.path.basename(tex_path)
            with open(mtl_path, "w") as f:
                f.write(f"newmtl material_0\nmap_Kd {tex_name}\n")
            
            logger.info(f"Mesh and texture saved to {output_path}")
        else:
            mesh.export(output_path)
            logger.info(f"Vertex-colored mesh saved to {output_path}")

def generate_3d_model(image_path, output_folder_path, model_path="stabilityai/TripoSR"):
    """
    Main entry point for generating a 3D model from a single image.
    
    Args:
        image_path (str): Path to the input image file.
        output_folder_path (str): Path where the final model will be saved.
        model_path (str): HuggingFace model ID or local path.
    """
    if not os.path.isfile(image_path):
        raise ValueError(f"Input file {image_path} does not exist.")
    
    if not os.path.exists(output_folder_path):
        os.makedirs(output_folder_path)

    try:
        pipeline = SingleView3DPipeline(model_path)
        processed_image = pipeline.preprocess(image_path)
        
        # Save preprocessed image for reference
        processed_image.save(os.path.join(output_folder_path, "input_processed.png"))
        
        output_mesh_path = os.path.join(output_folder_path, "model.obj")
        pipeline.generate_mesh(processed_image, output_mesh_path)
        
        logger.info(f"Successfully generated 3D model in {output_folder_path}")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        raise

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Single-View 3D Reconstruction")
    parser.add_argument("--input", required=True, help="Path to input image")
    parser.add_argument("--output", required=True, help="Path to output folder")
    parser.add_argument("--model", default="stabilityai/TripoSR", help="Model path/ID")
    
    args = parser.parse_args()
    
    try:
        generate_3d_model(args.input, args.output, args.model)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)