# MSDformer
[TPAMI 2026] Official Implementation of "MSDformer: Multi-scale Discrete Transformer For Time Series Generation"

## Related Papers
* SDformer: Similarity-driven Discrete Transformer For Time Series Generation, [NeurIPS 2024],[Paper Link](https://neurips.cc/virtual/2024/poster/94642), [Code](https://github.com/cmzsbql/SDformer)


## 1.Install the environment using yaml file
~~~
conda env create -f environment.yaml
~~~
## 2.Train Stage 1
~~~
python train_msvq.py --batch-size 128 --width 512 --lr 1e-4 --total-iter 400000 --lr-scheduler 200000 --code-dim 512 --nb-code 128 512 512 --patch-num 3 6 12 --down-t 2 --depth 3 --dilation-growth-rate 3 --out-dir ./output/output_fmri --dataname fmri --vq-act relu --quantizer ema_reset_sim --exp-name MS_VQVAE --window-size 24 --commit 0.01 --gpu 0 
~~~

## 3.Train Stage 2

~~~
python train_msdformer.py --exp-name MSARTM --batch-size 1024 --num-layers 1 --embed-dim-gpt 1024 --width 512 --code-dim 512 --nb-code 128 512 512 --patch-num 3 6 12 --n-head-gpt 16 --block-size 21 --ff-rate 4 --drop-out-rate 0.1 --resume-pth ./output/output_fmri/MS_VQVAE/net_best_ds.pth --vq-name VQVAE --out-dir ./output/output_fmri/ --total-iter 62500 --lr-scheduler 150000 --lr 0.0008 --dataname fmri  --depth 3 --quantizer ema_reset_sim --eval-iter 2500 --print-iter 500 --pkeep 0.9 --dilation-growth-rate 3 --vq-act relu --window-size 24 --gpu 0 
~~~

## Acknowledgement
This repo is built upon (Chen's Repo) [https://github.com/cmzsbql/SDformer], and we show sincerely thanks for Zhicheng's contributions.

## Citing

If our work has inspired your research, you can  consider citing us:
```BibTeX

@article{chen2024sdformer,
  title={Sdformer: Similarity-driven discrete transformer for time series generation},
  author={Chen, Zhicheng and Feng, Shibo and Zhang, Zhong and Xiao, Xi and Gao, Xingyu and Zhao, Peilin},
  journal={Advances in Neural Information Processing Systems},
  volume={37},
  pages={132179--132207},
  year={2024}
}

@article{feng2025msdformer,
  title={MSDformer: Multi-scale Discrete Transformer For Time Series Generation},
  author={Feng, Shibo and Chen, Zhicheng and Xiao, Xi and Zhang, Zhong and Li, Qing and Gao, Xingyu and Zhao, Peilin},
  journal={arXiv preprint arXiv:2505.14202},
  year={2025}
}

@article{li2026sdflow,
  title={SDFlow: Similarity-Driven Flow Matching for Time Series Generation},
  author={Li, Wei and Feng, Shibo and Wu, Pengcheng and Gao, Xingyu and Wu, Min and Zhao, Peilin},
  journal={arXiv preprint arXiv:2605.05736},
  year={2026}
}
