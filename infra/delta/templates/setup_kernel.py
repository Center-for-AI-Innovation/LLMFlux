#!/usr/bin/env python
"""
setup_kernel.py

This script creates (if necessary) a Jupyter kernel spec for the current conda environment
and then updates that kernel spec so that its environment includes the current process’s
LD_LIBRARY_PATH and possibly other relavent variables.

Usage examples:
    # Simply run the script. If the kernel spec doesn't exist, it will be created.
    setup_kernel.py

    # Force re-creation of the kernel spec even if one exists.
    setup_kernel.py --force

Optional arguments:
    --force         Force re-creation of the kernel spec, even if one already exists.
    --kernel-name   Name for the kernel spec. Defaults to the current conda environment name.
    --display-name  Display name for the kernel. Defaults to "Python (<kernel-name>)".
    -h, --help      Show this help message and exit.
"""

import os
import sys
import json
import argparse
import subprocess

def create_kernel(kernel_name, display_name):
    """
    Create a new kernel spec for the current Python/conda environment using ipykernel.
    The kernel spec is installed in the user's Jupyter kernels directory.
    """
    cmd = [
        sys.executable,
        '-m', 'ipykernel',
        'install',
        '--user',
        '--name', kernel_name,
        '--display-name', display_name
    ]
    print("Creating kernel spec with command:")
    print("  " + " ".join(cmd))
    subprocess.check_call(cmd)

def modify_kernel_spec(kernel_name, ld_library_path):
    """
    Locate the kernel spec file for the given kernel name and update its "env" key so that
    LD_LIBRARY_PATH is set to the provided value.
    """
    # Default user kernels directory (ipykernel installs into ~/.local/share/jupyter/kernels/)
    user_kernels_dir = os.path.join(os.path.expanduser("~"), ".local", "share", "jupyter", "kernels")
    kernel_dir = os.path.join(user_kernels_dir, kernel_name)
    kernel_spec_file = os.path.join(kernel_dir, "kernel.json")

    if not os.path.isfile(kernel_spec_file):
        print("Error: Kernel spec file not found at:")
        print("  {}".format(kernel_spec_file))
        sys.exit(1)

    print("Modifying kernel spec file at:")
    print("  {}".format(kernel_spec_file))
    
    # Read the existing kernel spec
    with open(kernel_spec_file, "r") as f:
        kernel_spec = json.load(f)

    # Ensure there's an "env" block; if not, create it.
    kernel_spec.setdefault("env", {})
    kernel_spec["env"]["LD_LIBRARY_PATH"] = ld_library_path

    # Write the updated spec back to file
    with open(kernel_spec_file, "w") as f:
        json.dump(kernel_spec, f, indent=2)
    print("Updated kernel spec with LD_LIBRARY_PATH =")
    print("  {}".format(ld_library_path))

def main():
    parser = argparse.ArgumentParser(
        description="Create/update the Jupyter kernel spec for the current conda environment so that "
                    "LD_LIBRARY_PATH is set to the current value.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-creation of the kernel spec even if it already exists."
    )
    parser.add_argument(
        "--kernel-name",
        default=None,
        help="Name for the kernel spec. Defaults to the current conda environment name (from CONDA_DEFAULT_ENV)."
    )
    parser.add_argument(
        "--display-name",
        default=None,
        help="Display name for the kernel. Defaults to 'Python (<kernel-name>)'."
    )

    args = parser.parse_args()

    # Grab LD_LIBRARY_PATH from the current environment
    ld_library_path = os.environ.get("LD_LIBRARY_PATH", "")
    if not ld_library_path:
        print("Warning: LD_LIBRARY_PATH is not set in the current environment.")

    # Determine the kernel name.
    # If not provided, default to the CONDA_DEFAULT_ENV variable or a fallback value.
    kernel_name = args.kernel_name or os.environ.get("CONDA_DEFAULT_ENV", "shared_env")
    display_name = args.display_name or "Python ({})".format(kernel_name)

    # Define the location of the expected kernel spec file.
    user_kernels_dir = os.path.join(os.path.expanduser("~"), ".local", "share", "jupyter", "kernels")
    kernel_dir = os.path.join(user_kernels_dir, kernel_name)
    kernel_spec_file = os.path.join(kernel_dir, "kernel.json")

    # Create the kernel spec if it does not exist or if forced.
    if not os.path.isfile(kernel_spec_file):
        print("Kernel spec not found; creating a new one.")
        create_kernel(kernel_name, display_name)
    elif args.force:
        print("Force flag is set; re-creating the kernel spec.")
        create_kernel(kernel_name, display_name)
    else:
        print("Kernel spec already exists. Updating the existing spec.")

    # Now update the kernel spec to set the LD_LIBRARY_PATH.
    modify_kernel_spec(kernel_name, ld_library_path)

if __name__ == "__main__":
    main()


