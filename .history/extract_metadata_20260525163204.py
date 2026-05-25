import zipfile

print("Extracting fma_metadata.zip...")
zipfile.ZipFile('fma_metadata.zip').extractall('data')
print("Extraction complete!")
