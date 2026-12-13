# G1-D + lab_shop simulation asset bundle

`assets_g1d_labshop.tar.gz` packages the simulation assets used by this repo.

```text
assets/unitree_ros/robots/g1_d_description/
Tasks/humanoid/h-map/examples/lab_3x6/assets/scenes/
```

## Extract

```bash
tar -xzf assets/assets_g1d_labshop.tar.gz -C /workspace
```

After extraction the default paths are:

```text
/workspace/assets/unitree_ros/robots/g1_d_description/g1_d_with_dex1_1.urdf
/workspace/Tasks/humanoid/h-map/examples/lab_3x6/assets/scenes/lab_shop.usda
```

The G1-D description directory contains the URDF plus **71 official STL meshes**.
If the assets are placed elsewhere, set:

```bash
export EGG_WAFFLE_ASSETS_ROOT=/path/to/workspace
```

## Verification

```text
size: 21 MB
sha256: 3b8c0910fbb3433a211aa4623d870fc949920d39b7fff59537c98bdd485220e6
tar entries: 78
STL meshes: 71
```

```bash
tar -tzf assets/assets_g1d_labshop.tar.gz | grep -E \
  "g1_d_with_dex1_1\.urdf|lab_shop\.usda"
```

> The bundle is provided for this simulation project. Confirm Unitree and
> `lab_shop.usda` asset redistribution terms before publishing or sharing it
> outside the project.
