{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = [
    pkgs.python38Packages.poetry
    pkgs.python38Packages.pytest
  ];
}
