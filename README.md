# PaSTA — Parametric Spatial Test for Associations 

**PaSTA (Parametric Spatial Test for Associations)** presents an analytical approach that infers the statistical significance of spatial association tests between spatial maps by estimating the **effective degrees of freedom** of the data.

---

## Installation

We provide both MATLAB and Python implementations of PaSTA.

### MATLAB

Download the `matlab_PaSTA` folder from the present repository and add it to your MATLAB path:

```matlab
addpath(genpath('matlab_PaSTA'))
```

### Python

The Python implementation is distributed via PyPI.  
You may also clone and install manually from the present repository.

> **Note**  
> The package is distributed on PyPI under the name **`brain-pasta`**,  
> but imported in Python as **`pasta`** after installation.


#### PyPI installation

```bash
pip install brain-pasta
```

#### Import in Python

```python
import pasta
```

---

## Example usage

To evaluate the association between spatial maps *x* and *y* given:

- spatial map ***x***, may contain NaN or Inf values.
- spatial map ***y***, may contain NaN or Inf values.
- spatial coordinates ***coord*** of observations

### PaSTA (stationary assumption)

#### MATLAB

```matlab
% take 15s to run (Apple Silicon M1 Pro) on fsaverage5 10k cortical map
% pasta_fit fields:
%   pef - significance p-value
%   rX - Pearson correlation coefficient
%   nef - effective sample size
pasta_fit = pasta(x, y, coord); %Euclidean distance
pasta_fit = pasta(x, y, coord, 'D', D); %input distance D in shape (N,N)
pasta_fit = pasta(x, y, coord, 'D', D_triu); %input distance D_triu = single(D(triu(true(N), 1)));
```

#### Python

```python
# take 13s to run (Apple Silicon M1 Pro) on fsaverage5 10k cortical map
# pef - significance p-value
# rX - Pearson correlation coefficient
# nef - effective sample size

import pasta
fit = pasta.pasta(x, y, coord) # Euclidean distance
fit = pasta.pasta(x, y, coord, D=D) # input distance D in shape (N,N)
fit = pasta.pasta(x, y, coord, D=D_triu) # input distance D_triu = D[np.triu_indices_from(D, k=1)]
pef, rX, nef = fit.pef, fit.rX, fit.nef
```

### PaSTA-NS (nonstationary assumption)

#### MATLAB

```matlab
% PaSTA-NS with data-driven parcellation
% take 20s to run (Apple Silicon M1 Pro) on fsaverage5 10k cortical map
% to control random seed, use 'random_state' argument and set to non-negative int
% use ['dim', 2] if geodesic distance, becaues geodesic distance is measured on 2D cortical sheet.
% pasta_fit fields:
%   pef - significance p-value
%   rX - Pearson correlation coefficient
%   nef - effective sample size
%   n_parc - number of data-driven parcellations for each map
pasta_fit = pasta(x, y, coord, 'xparc', 'auto', 'yparc', 'auto'); %Euclidean distance
pasta_fit = pasta(x, y, coord, 'D', D, 'xparc', 'auto', 'yparc', 'auto'); %input distance D in shape (N,N), if geodesic distance, include argument ['dim', 2]
pasta_fit = pasta(x, y, coord, 'D', D_triu, 'xparc', 'auto', 'yparc', 'auto'); %input distance D_triu = single(D(triu(true(N), 1)));
```

#### Python

```python
# PaSTA-NS with data-driven parcellation
# take 20s to run (Apple Silicon M1 Pro) on fsaverage5 10k cortical map
# to control random seed, use 'random_state' argument (e.g., random_state=123)
# use dim=2 if geodesic distance, becaues geodesic distance is measured on 2D cortical sheet.

import pasta
fit = pasta.pasta(x, y, coord, xparc="auto", yparc="auto") # Euclidean distance
fit = pasta.pasta(x, y, coord, D=D, xparc="auto", yparc="auto") # input distance D in shape (N,N)
fit = pasta.pasta(x, y, coord, D=D_triu, xparc="auto", yparc="auto") # input distance D_triu = D[np.triu_indices_from(D, k=1)]
fit = pasta.pasta(x, y, coord, D=D, xparc="auto", yparc="auto", random_state=123, dim=2) # example with random state and geodesic distance dimmension, D is geodesic distance here
pef, rX, nef = fit.pef, fit.rX, fit.nef
```

### Bilateral PaSTA (account for hemispheric symmetry)
Account for observation symmetry between brain hemispheres using a meta-analysis-like approach that combines the test results from both hemispheres. Acknowledgement: independently validated by Dr Leon Lotter and Dr Juergen Dukart.
#### MATLAB

```matlab
% Take an additional bool input argument "hemi" that is in the same shape as "x" and "y" and indicates hemispheric membership of each observation. Using "true" for one hemisphere and "false" for the other.
% pasta_fit fields:
%   pef - combined significance p-value
%   rX - Combined effect size (correlation coefficient) 
%   nef - combined meta analysis effective sample size
pasta_fit = pasta_bilateral(x, y, hemi, coord); % other optional kwargs are same as pasta()
```

#### Python

```python
# Take an additional bool input argument "hemi" that is in the same shape as "x" and "y" and indicates hemispheric membership of each observation. Using "True" for one hemisphere and "False" for the other.

import pasta
fit = pasta.pasta_bilateral(x, y, hemi, coord) # other optional kwargs are same as pasta()
pef, rX, nef = fit.pef, fit.rX, fit.nef # combined p-value, effect size, and effective sample size
```

---

## Memory and computational time benchmark

PaSTA estimates the covariance structure of data and has an $O(N^2)$ computational complexity in time and memory, where $N$ is the number of data points. 

**Memory**

Although memory can be a major concern when evaluating dense spatial maps, PaSTA optimized the memory use by processing square matrices in a blockwise manner (default block size 2,000) and avoided forming the memory-hard N-by-N matrices. 

- By default, PaSTA computes Euclidean distance between data on-the-fly from their spatial coordinates to minimize memory burden, enabling autocorrelation correction on dense maps (e.g., fsaverage164k and MNI152 2mm GM voxels) with less than $2GB$ memory when the default block size of 2,000 is used. 

- When a non-Euclidean (e.g., geodesic) distance metric is provided by the user, PaSTA will need more memory to store the distance input. The memory needed in practice depends on the format and precision of distance inputs, and the number of observations $N$. A typical modern personal laptop should be sufficient to evaluate moderately dense maps (e.g., civet41k and fsLR32k) with less than $6GB$ memory when using the default block size 2,000. Denser maps such as fsaverage164k may require workstation or cluster computing with more than $50GB$ memory.

Table below displays memory needed to run PaSTA and PaSTA-NS when compute Euclidean distance on-the-fly, using an input upper triangular distance vector in single precision, and using an input full N-by-N distance matrix in double precision. The latter two represents the minimum and maximum memory requirement when a non-Euclidean distance metric is used. PaSTA and PaSTA-NS used the default block size of 2,000 and are compared to spin test.

**Memory (GB) needed compared to spin test (1,000 surrogates)**

![Memory comparison](figs/memory.svg)
* Memory estimated by averaging 10 repetitive runs

**Time**

Despite the time complexity, PaSTA is typically faster than existing permutation methods that generate thousands of surrogates. 

Using a **single core Intel(R) Xeon(R) Gold 6448H CPU**, PaSTA evaluates **fsaverage10k brain mesh in 30 seconds**, **fsLR32k in 5 minutes**, **fsaverage164k in 2 hours**, and **MNI152-2mm GM voxels in 3 hrs**.

PaSTA-NS evaluates **fsaverage10k brain mesh in 50 seconds**, **fsLR32k in 7 minutess**, **fsaverage164k in 3 hours**, and **MNI152-2mm GM voxels in 3.5 hours**.

Table below displays computational time of PaSTA and PaSTA-NS (using the default 2,000 block size), compared to spin test with 1,000 surrogates. 
Gain in computational time is evident for sparse and moderately dense maps (fsLR4k to civet41k). The computational time of PaSTA / PaSTA-NS becomes comparable to spin test (1,000 surrogates) at fsaverage164k, but an improvement is expected when more surrogates are needed in permutation methods (e.g. 5,000 and more).

**Time (seconds) needed compared to spin test (1,000 surrogates)**

![Time comparison](figs/runtime.svg)
* Spin test implementation from [Spin test GitHub](https://github.com/spin-test/spin-test)
* Computational time evaluated using a single core Intel(R) Xeon(R) Gold 6448H with MATLAB 2023a
* Computational time estimated by averaging 10 repetitive runs
---

## Disclaimer
The Python version of brain-pasta 1.0.0 was developed with assistance from agentic AI (GPT 5.6), based on the matlab implementation and brain-pasta 0.0.0. The authors reviewed and validated the code before release, with test case including: 
1. memory efficiency with 32k resolution (~3min on Mac M1 Pro); 
2. distance matrix and vector inputs; 
3. stationary and nonstationary data; 
4. missing data;
5. parallel computing.

Results for example test data are consistent between matlab and python implementations.

---

## Documentation

For full documentation and additional examples, see
[PaSTA documentation](https://brainpasta.readthedocs.io/en/latest/)
