{ pkgs ? import <nixpkgs> {
  config= {
      allowUnfree = true;
      cudaSupport = true;
  };
} }:
pkgs.mkShell {
  buildInputs = [
    pkgs.python38Packages.poetry
    pkgs.python38Packages.pandas
    pkgs.python38Packages.pytorch-bin
    pkgs.cudaPackages.cudatoolkit_11
    pkgs.python38Packages.pytest
    pkgs.python38Packages.tkinter
  ];
  shellHook = ''
    export __NV_PRIME_RENDER_OFFLOAD=1
    export __NV_PRIME_RENDER_OFFLOAD_PROVIDER=NVIDIA-G0
    export __GLX_VENDOR_LIBRARY_NAME=nvidia
    export __VK_LAYER_NV_optimus=NVIDIA_only
    poetry install
    poetry shell
  '';
}
