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
    pkgs.python310Packages.black
    pkgs.poetry
  ];
  shellHook = ''
	export __NV_PRIME_RENDER_OFFLOAD=1
	export __NV_PRIME_RENDER_OFFLOAD_PROVIDER=NVIDIA-G0
	export __GLX_VENDOR_LIBRARY_NAME=nvidia
	export __VK_LAYER_NV_optimus=NVIDIA_only
	alias gci="./hooks/pre-commit && git commit -n"
  alias syncdata="rsync -av $sunbird:/scratch/s.2026353/ffr-cfd/data/models/* data/models/"
	'';
}
