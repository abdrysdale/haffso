{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = [
    pkgs.python38Packages.poetry
    pkgs.python38Packages.pandas
    pkgs.python38Packages.pytorch
    pkgs.python38Packages.pytest
    pkgs.python38Packages.tkinter
  ];
  shellHook = ''
    poetry shell
  '';
}
