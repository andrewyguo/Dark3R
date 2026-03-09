# Dark3RNeRF in Nerfstudio
This repository contains an implementation of Dark3RNeRF inside the Nerfstudio framework. Currently, we have the following methods:

1. `dark3rnerf-nerfacto`: Dark3RNeRF implemented on the Nerfacto backbone.

## Installation

### 1 - Install Nerfstudio
Ensure that nerfstudio has been installed according to the [instructions](https://github.com/nerfstudio-project/nerfstudio?tab=readme-ov-file#1-installation-setup-the-environment).

### 2 - Install this extension (Dark3RNeRF)

Clone or fork this repository and run the commands:

```
conda activate nerfstudio # Make sure this is the conda environment nerfstudio was installed in. 
cd dark3rnerf/
pip install -e .
ns-install-cli
```


### Additional Install Notes
#### Circular Import Issue
I ran into a circular import issue. I found this related issue to be very helpful in getting past the circular import issue.

https://github.com/nerfstudio-project/nerfstudio/issues/2664


## Running the new method
This repository creates a new Nerfstudio method named "dark3rnerf-nerfacto". To train with it, run the command:
```
ns-train dark3rnerf-nerfacto \
    --data  <Path to transforms.json from Dark3R > \
    --experiment-name <Where the output is>  
```

To see the full list of options, please run `ns-train dark3rnerf-nerfacto -h`.

## Rendering Test Views

To render test views, run the command:

```
$dir=<output dir of your dark3rnerf-nerfacto training run. Should contain configl.yml and checkpoints>

# for raw RGB, run:
ns-render dataset \
    --load-config $dir/config.yml \
    --output-path $dir \
    --rendered-output-names raw-rgb --split val

# for depth, run:
ns-render dataset \
    --load-config $dir/config.yml \
    --output-path $dir \
    --rendered-output-names raw-depth --split val
```

Note that this will render views at the provided camera poses used to train the NeRF. By default, 90% of images are used for `train`, and 10% are for `val`. The `val` images are picked evenly across the trajectory. To see other options, run:

```
ns-train dark3rnerf-nerfacto dark3rnerf-dataparser --help
```


### Visualizing Reconstruction Results
Dark3R-NeRF renders out images directly in raw. In order to view them, please use `simple_isp/run_isp.py` inside the main folder.

### Computing Metrics
Metrics can be computed with the script `simple_isp/eval_photometric.py` inside the main folder.

