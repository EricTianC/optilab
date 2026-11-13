{
  description = "OptiLab Wayland desktop interaction tools";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forEachSystem = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in {
      devShells = forEachSystem (pkgs: {
        default = pkgs.mkShellNoCC {
          packages = with pkgs; [ grim ydotool wtype wl-clipboard ];
          shellHook = ''
            mkdir -p "$PWD/.agent_works"
            export YDOTOOL_SOCKET="$PWD/.agent_works/ydotool.sock"
            echo "Desktop tools ready. Start ydotoold --socket-path=\"$YDOTOOL_SOCKET\" before using ydotool."
            echo "ydotoold requires read/write access to /dev/uinput; grim requires a Wayland compositor supporting screencopy."
          '';
        };
      });
    };
}
