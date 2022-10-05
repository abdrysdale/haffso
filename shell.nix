{ pkgs ? import <nixpkgs> { 
	config = {
		allowUnfree = true;
		cudaSupport = true;
	};
} }:
pkgs.mkShell {
  NIX_SHELL_PRESERVE_PROMPT=1;
  buildInputs = [
    pkgs.nbstripout
    pkgs.cudaPackages.cudatoolkit_11_6
    pkgs.python310Packages.black
    pkgs.python310Packages.poetry
  ];
  shellHook = ''
	export __NV_PRIME_RENDER_OFFLOAD=1
	export __NV_PRIME_RENDER_OFFLOAD_PROVIDER=NVIDIA-G0
	export __GLX_VENDOR_LIBRARY_NAME=nvidia
	export __VK_LAYER_NV_optimus=NVIDIA_only
	alias gci="./hooks/pre-commit && git commit -n"
	'';
}
