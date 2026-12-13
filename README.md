# Accurate and robust cardiotoxicity prediction via integrating diverse multimodal fusion strategies

This is a PyTorch implementation of FusionCTox.

## Data splitting

Before running the code, you need to split the datasets according to your requirements.
```
cd dataset/
mkdir datas
python split.py --ds herg/cav/nav --rs 0/1/2/3/4
```

## Training

Get fingerprints first
```
cd src/
mkdir fps
python get_fp.py
```

Train the four submodels first
```
mkdir ckpts results
python train_fp.py --data herg/cav/nav --rs 0/1/2/3/4
python train_concat.py --data herg/cav/nav --rs 0/1/2/3/4
python train_film.py --data herg/cav/nav --rs 0/1/2/3/4
python train_sum.py --data herg/cav/nav --rs 0/1/2/3/4
```

Obtain the final results of FusionCTox
```
python prediction.py --data herg/cav/nav --rs 0/1/2/3/4
```

If you find our work useful for your research, please consider citing:
```
@article{lin2026ensemble,
  title={Ensemble of Diverse Multi-View Feature Fusion for Simple and Effective Cardiotoxicity Prediction},
  author={Lin, Wei and Fung, Chi Chung Alan},
  journal={AI},
  volume={7},
  number={12},
  pages={513},
  year={2026},
  publisher={Multidisciplinary Digital Publishing Institute}
}
```
