# BayesianNN

Experimental implementation of a true Bayesian Neural Network in PyTorch. The goal is to explore the computational cost and associated problematics of this architecture.

## What makes it "true" BNN

Each weight is not a scalar but a distribution — parameterized by a **mean** and a **standard deviation**. During inference, weights are sampled from these distributions, making every forward pass stochastic.

## Inference method

Undefined.

## Uncertainty estimation

The main observable of interest: given an input, run multiple forward passes (each sampling different weights) and aggregate the output distributions. The **spread of the predictions** (std across samples) serves as the uncertainty estimate.

## Goals

- Understand the computational overhead of maintaining and sampling weight distributions compared to a standard NN
- Study the behavior of weight posteriors during training
- Produce meaningful uncertainty estimates on predictions

## Tasks

### Current — XOR Gate

Binary classification on the XOR problem. Simple enough to validate that the BNN learns correctly and that uncertainty estimates behave as expected (e.g. high confidence near training points, higher uncertainty elsewhere).

### Planned

- Digit classification (e.g. MNIST or similar CNN-based task) to study how the architecture scales
