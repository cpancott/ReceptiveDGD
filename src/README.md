## Example Usage

For example usage run `python ./src/main.py --model dgd`

The main file will call the standard configuration and execute the training and validation for the dgd with a receptive field on a demo dataset with 10 clusters.
After execution in the `Experiments` folder you can find loss functions for train and validation, PCA plot of the latent spaces
and `.csv` files for lower dimensional representation of the input data.


## Personal Usage

You can check arguments with the helper function `python ./src/main.py -h`.

Currently the code works with `csv` or `npy` files. If you want to use your own dataset put it into the data folder and run:

`python ./src/main.py --data_dir ./data/your_dataset` 

The code buy default run on `cpu` but you can easily switch to `gpu` passing the `--device cuda ` option.


### PCA plot of the latent space

The code automatically check for `label` in `your_dataset` columns if you pass a `csv` file to color PCA plots (which can represent tumor types, clusters and so on). 
If you do not have a `label` column or you use `.npy` files the code will generate a PCA of the latent spaces without color mapping.