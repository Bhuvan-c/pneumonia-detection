import os
from PIL import Image

def convert_png_to_jpeg(source_folder, destination_folder):
    """
    Converts all PNG files in source_folder to JPEG and saves them in destination_folder.
    """
    
    # 1. Create the destination folder if it doesn't exist
    if not os.path.exists(destination_folder):
        os.makedirs(destination_folder)
        print(f"Created directory: {destination_folder}")

    # 2. Loop through all files in the source directory
    files_processed = 0
    
    for filename in os.listdir(source_folder):
        if filename.lower().endswith(".png"):
            file_path = os.path.join(source_folder, filename)
            
            try:
                # Open the image
                with Image.open(file_path) as img:
                    
                    # 3. Handle Transparency (PNGs can be RGBA, JPEGs must be RGB)
                    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
                        # Create a white background image
                        background = Image.new("RGB", img.size, (255, 255, 255))
                        # Paste the PNG on top (using the alpha channel as a mask)
                        if img.mode == 'P':
                            img = img.convert('RGBA')
                        background.paste(img, mask=img.split()[3]) # 3 is the alpha channel
                        img = background
                    else:
                        # Just convert to RGB to ensure compatibility
                        img = img.convert("RGB")

                    # 4. Construct the new filename (change extension to .jpg)
                    base_name = os.path.splitext(filename)[0]
                    new_filename = base_name + ".jpg"
                    destination_path = os.path.join(destination_folder, new_filename)

                    # 5. Save as JPEG
                    img.save(destination_path, "JPEG", quality=90)
                    print(f"Converted: {filename} -> {new_filename}")
                    files_processed += 1

            except Exception as e:
                print(f"Error converting {filename}: {e}")

    print(f"\n--- Processing Complete ---")
    print(f"Total images converted: {files_processed}")
    print(f"Saved to: {destination_folder}")

# --- CONFIGURATION ---
# Change these paths to match your actual folders
# You can use absolute paths (e.g., "C:/Users/Name/Pictures/PNGs") 
# or relative paths (e.g., "./png_images")

SOURCE_DIR = "archive/PNEUMONIA"
DEST_DIR = "png_to_jpeg_converted/PNEUMONIA"

if __name__ == "__main__":
    # Check if source directory exists before running
    if os.path.exists(SOURCE_DIR):
        convert_png_to_jpeg(SOURCE_DIR, DEST_DIR)
    else:
        print(f"Error: Source directory '{SOURCE_DIR}' does not exist.")