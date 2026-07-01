# Project Title

An unsupervised segmentation model to detect defects in metal plates.

## Description

The project in its current state is incomplete. The preprocessing.py file contains code to detect the corners of the part using traditional machine vision techniques (blob detection/edge finding) and then to transform the image to remove the perspective and make the parts appear flat and square. The corner finding works well in most cases but occasionally fails when the thresholding fails to mask out the hook that the part is hanging from.

The main.ipynb file iterates over the train and test set, applies the corner finding and perspective transformation, and saves the images in a new directory. It then attempts to train an anomalib unsupervised segmentation model, although this is not yet complete.

Ideally, the corner finding would have better error handling (throw an error when any of the detected corners are outside the bounds of the image) and the preprocessing would have been done as a proper transform to the anomalib datamodule.
