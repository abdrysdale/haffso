{ pkgs ? import <nixpkgs> { } }:
let
  container_name = "haffso:latest";
  data_dir = "/mnt/veracrypt1/";
  port="8888:8888";
in
pkgs.mkShell {
  buildInputs = [
    pkgs.black
    pkgs.nbstripout
  ];
  shellHook = ''
    alias build="docker build -t ${container_name} ."
    alias run="docker run -v "$(pwd)":/app -v ${data_dir}:/data ${container_name}"
    alias shell="docker run -it -v "$(pwd)":/app -v ${data_dir}:/data ${container_name} sh"
    alias lab="docker run -it -v "$(pwd)":/app -v ${data_dir}:/data -p ${port} ${container_name} jupyter lab --ip 0.0.0.0 --no-browser --allow-root"
	alias prun="docker run -v "$(pwd)":/app -v ${data_dir}:/data -p ${port} ${container_name}"
	alias gci="./hooks/pre-commit && git commit -n"
	'';
}
