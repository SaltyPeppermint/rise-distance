{
  description = "rise-distance dev shell";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    fenix = {
      url = "github:nix-community/fenix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      nixpkgs,
      flake-utils,
      fenix,
      ...
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs { inherit system; };

        # toolchain = fenix.packages.${system}.stable.toolchain;

        # toolchain = fenix.packages.${system}.latest.toolchain;

        # toolchain = fenix.packages.${system}.fromToolchainFile {
        #   file = ./rust-toolchain.toml;
        #   sha256 = pkgs.lib.fakeSha256; # replace with real hash after first build
        # };

        # Stable with custom components
        toolchain = fenix.packages.${system}.stable.withComponents [
          "cargo"
          "rustc"
          "rust-src"
          "rustfmt"
          "clippy"
          "rust-analyzer"
        ];
      in
      {
        devShells.default = pkgs.mkShell {
          # tikv-jemalloc-sys builds vendored jemalloc from C at -O0 (debug) with
          # -Werror. Nix's cc-wrapper injects -D_FORTIFY_SOURCE via the `fortify`
          # hardening flags, and glibc's features.h then warns that _FORTIFY_SOURCE
          # needs optimization, which -Werror turns fatal and configure aborts on.
          # Disabling fortify here lets that build through.
          hardeningDisable = [
            "fortify"
            "fortify3"
          ];

          nativeBuildInputs = [
            toolchain
          ]
          ++ (with pkgs; [
            lldb
            clang
            lld
            valgrind
            pkg-config
            uv
            fish
            util-linux
            cargo-nextest
            cargo-expand
            cargo-show-asm
            cargo-unused-features
            cargo-wizard
            cargo-udeps
            cargo-sweep
            samply
            typst
            typstyle
            prek
            nil
            nixd
            nixfmt
            deadnix
            statix
          ]);

          buildInputs = with pkgs; [
            cbc
            openssl
          ];

          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (
            with pkgs;
            [
              cbc
              openssl
              stdenv.cc.cc.lib
            ]
          );

          TYPST_FONT_PATHS = pkgs.lib.makeSearchPath "share/fonts" (
            with pkgs;
            [
              fira
              fira-mono
              fira-math
            ]
          );
        };
      }
    );
}
