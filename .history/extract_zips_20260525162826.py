import zipfile
import os

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

# Extract both zip files
print("Extracting fma_small.zip...")
zipfile.ZipFile('fma_small.zip').extractall('data')
print("Extracting fma_metadata.zip...")
zipfile.ZipFile('fma_metadata.zip').extractall('data')
print("Extraction complete!")
