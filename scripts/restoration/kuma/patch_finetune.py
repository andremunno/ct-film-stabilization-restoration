"""Patch a MambaOFR checkout for the flow fine-tuning, on top of patch_mambaofr.py.

    python patch_finetune.py ~/MambaOFR --fixed $DATA/fixed_reds --val-flows $DATA/fixed_reds_val_flows

Changes (each checked before it is applied; re-running is harmless):
1. trainer: dataset name ``REDS_fixed`` reads the fixed samples of
   scripts/restoration/make_fixed_reds.py (vunroll.restoration.fixed_reds.FixedREDS).
2. trainer: with ``flow: tvl1`` in the training dataset config, ``comp_flow`` returns the
   precomputed TV-L1 flows of each batch instead of running RAFT (in training and in the
   periodic validation, whose TV-L1 flows are read from ``dataroot_flow``).
3. trainer: MAMBAOFR_INIT=<models folder>:<iteration> starts from the weights of G and D of a
   previous run (new optimizers, iteration 0); MAMBAOFR_RESUME still resumes a run.
4. configs/RNN_Swin_4_ft_raft.yaml and RNN_Swin_4_ft_tvl1.yaml: the Kuma config with the fixed
   samples, a constant learning rate (--lr) and checkpoints/validation every 2000/4000 iterations.
   The two differ only by ``flow``.
"""

import argparse
from pathlib import Path

import yaml

DATASET = """        if config['datasets']['train']['name']=='REDS_fixed':  ## fixed degraded samples (flow fine-tuning)
            from vunroll.restoration.fixed_reds import FixedREDS
            self.train_dataset=FixedREDS(config['datasets']['train'])
"""

INIT = """        init = os.environ.get("MAMBAOFR_INIT")  ## <models folder>:<iteration>, weights only
        if init and not os.environ.get("MAMBAOFR_RESUME"):
            models, it = init.rsplit(':', 1)
            it = str(int(it)).zfill(5)
            self.netG.load_state_dict(torch.load(os.path.join(models, f'net_G_{it}.pth'), map_location='cpu')['netG'])
            self.netD.load_state_dict(torch.load(os.path.join(models, f'net_D_{it}.pth'), map_location='cpu')['netD'])
            self.logger.info(f'Initialized G and D from {models}, iteration {it}')
"""

FLOW_SETUP = """
        self.flow_mode = config['datasets']['train'].get('flow', 'raft')  ## raft (upstream) or tvl1 (precomputed)
        if self.flow_mode == 'tvl1':
            from vunroll.restoration.mambaofr import use_precomputed_flow
            use_precomputed_flow(self.netG.module if hasattr(self.netG, 'module') else self.netG)
            self.val_flows = config['datasets']['val']['dataroot_flow']
        self.logger.info(f'Flow for alignment: {self.flow_mode}')

    def set_flow(self, forward_flow, backward_flow):
        net = self.netG.module if hasattr(self.netG, 'module') else self.netG
        net.precomputed_flow = (forward_flow, backward_flow)
"""

TRAIN_FLOW = """                lq, gt = data['lq'].cuda(), data['gt'].cuda()
                if 'fflow' in data:
                    self.set_flow(data['fflow'].cuda(), data['bflow'].cuda())
"""

VAL_FLOW = """                self.part_lq = current_part['lq'].cuda()
                if getattr(self, 'flow_mode', 'raft') == 'tvl1' and self.part_lq.shape[1] > 1:
                    from vunroll.restoration.mambaofr import FlowBank
                    frames = list(range(i, i + self.part_lq.shape[1]))
                    self.set_flow(*FlowBank(os.path.join(self.val_flows, clip_name)).window(frames, tuple(self.part_lq.shape[-2:])))
"""


def replace_once(path, old, new):
    text = path.read_text()
    if new in text:
        return
    assert text.count(old) == 1, f"{path}: expected text found {text.count(old)} times:\n{old}"
    path.write_text(text.replace(old, new, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument("--fixed", required=True, help="folder of sample_*.npz (make_fixed_reds.py train)")
    ap.add_argument(
        "--val-flows", required=True, help="TV-L1 of the validation clips (make_fixed_reds.py val)"
    )
    ap.add_argument("--lr", type=float, default=5e-5, help="constant learning rate of G and D")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument(
        "--tag", default="", help="config name suffix, e.g. decoys -> RNN_Swin_4_ft_raft_decoys.yaml"
    )
    args = ap.parse_args()
    repo = Path(args.repo).expanduser()
    trainer = repo / "VP_code/trainer_gan.py"
    assert "MAMBAOFR_RESUME" in trainer.read_text(), "run patch_mambaofr.py first"

    replace_once(
        trainer,
        "            self.train_dataset=Film_dataset_4(config['datasets']['train'])\n",
        "            self.train_dataset=Film_dataset_4(config['datasets']['train'])\n" + DATASET,
    )
    replace_once(
        trainer,
        "            self.logger.info(f'Resumed from iteration {self.iteration}, epoch {self.start_epoch}')\n",
        "            self.logger.info(f'Resumed from iteration {self.iteration}, epoch {self.start_epoch}')\n"
        + INIT,
    )
    replace_once(
        trainer,
        "            self.netD = DDP(self.netD, device_ids=[opts.local_rank])\n",
        "            self.netD = DDP(self.netD, device_ids=[opts.local_rank])\n" + FLOW_SETUP,
    )
    replace_once(trainer, "                lq, gt = data['lq'].cuda(), data['gt'].cuda()\n", TRAIN_FLOW)
    replace_once(trainer, "                self.part_lq = current_part['lq'].cuda()\n", VAL_FLOW)

    base = yaml.safe_load((repo / "configs/RNN_Swin_4_kuma.yaml").read_text())
    for flow in ("raft", "tvl1"):
        cfg = yaml.safe_load(yaml.safe_dump(base))
        train = cfg["datasets"]["train"]
        train.update(
            name="REDS_fixed",
            dataroot_fixed=str(Path(args.fixed).resolve()),
            flow=flow,
            num_worker_per_gpu=args.workers,
        )
        cfg["datasets"]["val"]["dataroot_flow"] = str(Path(args.val_flows).resolve())
        cfg["trainer"].update(lr=args.lr, gan_lr=args.lr, nepoch_steady=1000, nepoch_decay=1000)
        cfg["logger"]["save_checkpoint_freq"] = 2000
        cfg["val"]["val_freq"] = 4000
        suffix = f"_{args.tag}" if args.tag else ""
        (repo / f"configs/RNN_Swin_4_ft_{flow}{suffix}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("patched", repo, "for the flow fine-tuning")


if __name__ == "__main__":
    main()
