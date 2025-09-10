#!/usr/bin/env python3
"""
Install required packages for soil moisture processing.

This script helps install the necessary dependencies for the chunked processing.
"""

import subprocess
import sys

def install_package(package):
    """Install a package using pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✓ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError:
        print(f"✗ Failed to install {package}")
        return False

def main():
    """Install required packages."""
    
    print("Installing required packages for soil moisture processing...")
    print()
    
    # Core packages (required)
    core_packages = [
        "numpy",
        "xarray",
        "netcdf4",
        "h5netcdf",
        "scipy",
        "tqdm",  # For progress bars
        "psutil",  # For memory monitoring
    ]
    
    # Optional packages (recommended for better performance)
    optional_packages = [
        "xesmf",  # For high-quality regridding (requires ESMF)
        "dask",   # For better memory management
    ]
    
    print("Installing core packages...")
    success_count = 0
    for package in core_packages:
        if install_package(package):
            success_count += 1
    
    print(f"\nCore packages: {success_count}/{len(core_packages)} installed successfully")
    
    print("\nInstalling optional packages...")
    optional_success = 0
    for package in optional_packages:
        if install_package(package):
            optional_success += 1
    
    print(f"Optional packages: {optional_success}/{len(optional_packages)} installed successfully")
    
    if success_count == len(core_packages):
        print("\n✓ All core packages installed successfully!")
        print("You can now run the chunked processing scripts.")
    else:
        print("\n⚠ Some core packages failed to install.")
        print("You may need to install them manually or check your environment.")
    
    if optional_success < len(optional_packages):
        print("\nNote: Some optional packages failed to install.")
        print("- xesmf provides better regridding but requires ESMF system library")
        print("- The scripts will work with fallback methods if these are missing")

if __name__ == "__main__":
    main()

