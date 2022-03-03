{ pkgs ? import <nixpkgs> { } }:
let
  container_name = "haffso:latest";
  data_dir = "/data/";
  port="8888:8888";
in
pkgs.mkShell {
  buildInputs = [
    pkgs.black
    pkgs.nbstripout
  ];
  shellHook = ''
	alias gci="./hooks/pre-commit && git commit -n"
	'';
}
