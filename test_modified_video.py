
import os
import shutil

print("TRUSTVAULT MODIFIED VIDEO TEST")
print("--------------------------------")

original_path = input(
    "Enter the full path of your original registered video: "
).strip().strip('"')

if not os.path.isfile(original_path):
    print("ERROR: Original video not found.")
    raise SystemExit

folder = os.path.dirname(original_path)
filename = os.path.basename(original_path)

name, extension = os.path.splitext(filename)

modified_path = os.path.join(
    folder,
    name + "_modified" + extension
)

# Create a separate copy
shutil.copy2(original_path, modified_path)

# Add a harmless test marker to the copy
with open(modified_path, "ab") as file:
    file.write(b"\nTRUSTVAULT TEST MODIFICATION")

print("\nMODIFIED COPY CREATED")
print("Original:", original_path)
print("Modified:", modified_path)

print("\nOriginal video has NOT been changed.")
