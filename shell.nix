{ pkgs ? import (fetchTarball "https://github.com/NixOS/nixpkgs/archive/4c87cb87a2db6b9eb43541c1cf83f2a2f725fa25.tar.gz") {} }:

let
  singularity = import (fetchTarball "https://github.com/NixOS/nixpkgs/archive/7aa0ff7dfd3bca1dd076231ca3b20716848cae53.tar.gz") {};

in 
pkgs.mkShell {
  buildInputs = [
    pkgs.python38Packages.poetry
    pkgs.python38Packages.pandas
    pkgs.python38Packages.pytest
    pkgs.python38Packages.tkinter
    singularity.singularity
  ];
  shellHook = ''
    poetry shell
  '';
}
