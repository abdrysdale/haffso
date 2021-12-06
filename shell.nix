{ pkgs ? import <nixpkgs> { } }:
let
  container_name = "haffso:latest";
in
pkgs.mkShell {
  buildInputs = [
    pkgs.black
  ];
  shellHook = ''
    alias run="docker run -v "$(pwd)":/app ${container_name}"
    alias build="docker build -t ${container_name}"
  '';
}
