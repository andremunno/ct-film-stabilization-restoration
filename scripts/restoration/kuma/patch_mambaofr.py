"""Patch a MambaOFR checkout (commit 0a53f6d) for training on Kuma, and write our config.

    python patch_mambaofr.py ~/MambaOFR --reds-train ... --reds-val-gt ... --reds-val-lq ... --noise ...

Changes, each checked before it is applied (re-running is harmless):
1. dataset: training clips read frame ``frame`` instead of the first frames of the clip
   (upstream indexes the file list by position in the sampled window, so every sample
   starts at frame 0 whatever centre frame was drawn).
2. trainer: resume from a saved iteration (MAMBAOFR_RESUME=<iteration>), restoring
   G, D, both optimizers and their learning rates; the experiment folder is then kept.
3. degradation: skip the 1x1 MinFilter (an identity), which crashes Pillow >= 12 with a
   floating-point exception (SIGFPE kills the data-loader worker).
4. RAFT/SPyNet weights loaded with map_location="cpu": torch.load would otherwise put them,
   and a CUDA context, on GPU 0 from every DDP process, which runs GPU 0 out of memory on 4 GPUs.
5. one process per GPU (MAMBAOFR_RANK, MAMBAOFR_DIST_URL, set by kuma/common.sh run_ranks):
   with mp.spawn every rank imports the model code, which opens a CUDA context (~0.4 GB) on GPU 0
   before set_device; on the 46 GB L40S, already ~44 GB full per rank, GPU 0 then runs out of
   memory. Each process now sees only its own GPU; the job script archives the old output folder.
6. disk writes during training survive a transient full disk (Kuma's /scratch returned ENOSPC at
   74% use and stopped a 15-hour run): training and validation images are skipped with a warning,
   checkpoints are retried 3 times one minute apart, then skipped (the next one is 5000 iterations on);
   the optimizer file is written last and atomically, so MAMBAOFR_RESUME=latest only finds complete ones.
7. configs/RNN_Swin_4_kuma.yaml: the authors' RNN_Swin_4 config with our data paths and
   a worker count that fits the 8 cores per L40S on Kuma (data loading runs the
   degradation model, so it is CPU-bound).
"""

import argparse
from pathlib import Path

import yaml

RESUME = """
        self.start_epoch = 0
        resume = os.environ.get("MAMBAOFR_RESUME")
        if resume:
            models = self.config['path']['models']
            it = str(int(resume)).zfill(5)
            self.netG.load_state_dict(torch.load(os.path.join(models, f'net_G_{it}.pth'), map_location='cpu')['netG'])
            self.netD.load_state_dict(torch.load(os.path.join(models, f'net_D_{it}.pth'), map_location='cpu')['netD'])
            state = torch.load(os.path.join(models, f'optimizer_{it}.pth'), map_location='cpu')
            self.optimizer_G.load_state_dict(state['optimG'])
            self.optimizer_D.load_state_dict(state['optimD'])
            self.iteration, self.start_epoch = state['iteration'], state['epoch']
            self.old_lr = max(g['lr'] for g in self.optimizer_G.param_groups)
            self.old_gan_lr = self.optimizer_D.param_groups[0]['lr']
            self.logger.info(f'Resumed from iteration {self.iteration}, epoch {self.start_epoch}')
"""


def replace_once(path, old, new):
    text = path.read_text()
    if new in text:
        return
    assert text.count(old) >= 1, f"{path}: expected text not found:\n{old}"
    path.write_text(text.replace(old, new, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument(
        "--reds-train", required=True, help="REDS train_sharp folder (000/, 001/, ... with 00000000.png)"
    )
    ap.add_argument("--reds-val-gt", required=True)
    ap.add_argument("--reds-val-lq", required=True)
    ap.add_argument(
        "--noise", required=True, help="scratch texture templates (noise_data) from the RTN repository"
    )
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    repo = Path(args.repo).expanduser()

    replace_once(
        repo / "VP_code/data/dataset.py",
        "img_gt_path = os.path.join(current_gt_root, clip_name, new_clip_sequence[tmp_id])",
        "img_gt_path = os.path.join(current_gt_root, clip_name, new_clip_sequence[frame if self.is_train else tmp_id])",
    )
    trainer = repo / "VP_code/trainer_gan.py"
    replace_once(trainer, "        self.setup_optimizers()\n", "        self.setup_optimizers()\n" + RESUME)
    replace_once(
        trainer, "for epoch in range(self.epoch):", "for epoch in range(self.start_epoch, self.epoch):"
    )
    replace_once(
        repo / "VP_code/main_gan.py",
        "    mkdir_and_rename(config['path']['experiments_root'])",
        "    if not os.environ.get('MAMBAOFR_RESUME'):\n        mkdir_and_rename(config['path']['experiments_root'])",
    )

    replace_once(
        repo / "VP_code/data/Data_Degradation/texture_augmentation.py",
        "      final_texture = final_texture.filter(ImageFilter.MinFilter(dilation_kernel_size))\n",
        "      if dilation_kernel_size > 1:  # MinFilter(1) is an identity and crashes Pillow >= 12\n"
        "        final_texture = final_texture.filter(ImageFilter.MinFilter(dilation_kernel_size))\n",
    )

    replace_once(
        repo / "VP_code/models/raft_flow.py",
        "model.load_state_dict(torch.load(opts.model))",
        "model.load_state_dict(torch.load(opts.model, map_location='cpu'))",
    )
    replace_once(
        repo / "VP_code/models/spynet.py",
        "for k, v in torch.load(load_path).items():",
        "for k, v in torch.load(load_path, map_location='cpu').items():",
    )

    main = repo / "VP_code/main_gan.py"
    replace_once(
        main,
        "    opts.global_rank = opts.node_rank*opts.gpus + gpu",
        "    opts.global_rank = int(os.environ.get('MAMBAOFR_RANK', opts.node_rank*opts.gpus + gpu))  # one process per GPU",
    )
    replace_once(
        main,
        "    mp.spawn(main_worker, nprocs=opts.gpus, args=(config_dict, opts,))",
        "    if os.environ.get('MAMBAOFR_RANK') is not None:  # one process per GPU, CUDA_VISIBLE_DEVICES set by the job\n"
        "        opts.dist_url = os.environ['MAMBAOFR_DIST_URL']\n"
        "        main_worker(0, config_dict, opts)\n"
        "    else:\n"
        "        mp.spawn(main_worker, nprocs=opts.gpus, args=(config_dict, opts,))",
    )
    replace_once(
        repo / "VP_code/utils/util.py",
        "    if os.path.exists(path):\n        new_name = path + '_archived_' + get_time_str()",
        "    if os.path.exists(path) and os.environ.get('MAMBAOFR_RANK') is None:  # per-GPU processes: the job archives\n"
        "        new_name = path + '_archived_' + get_time_str()",
    )

    trainer = repo / "VP_code/trainer_gan.py"
    show = (
        "vutils.save_image(saved_results.data.cpu(),os.path.join(self.config['path']['experiments_root'],"
        "'training_show_%s.png'%(current_iter)),nrow=self.config['datasets']['train']['num_frame'], padding=0, normalize=False)"
    )
    replace_once(
        trainer,
        "            " + show,
        "            try:  # a training image is only for us: a full disk must not stop the run\n"
        "                " + show + "\n"
        "            except OSError as e:\n"
        "                print('could not save the training image:', e, flush=True)",
    )
    replace_once(
        trainer,
        "                os.makedirs(dir_name, exist_ok=True)\n                cv2.imwrite(save_place,sr_img)",
        "                try:  # validation images are only for us\n"
        "                    os.makedirs(dir_name, exist_ok=True)\n"
        "                    cv2.imwrite(save_place,sr_img)\n"
        "                except OSError as e:\n"
        "                    print('could not save a validation image:', e, flush=True)",
    )
    replace_once(
        trainer,
        "    def save_model(self, epoch, it):\n",
        "    def save_model(self, epoch, it):  # retried: a transient full disk must not stop a 3-day run\n"
        "        for attempt in range(3):\n"
        "            try:\n"
        "                return self._save_model(epoch, it)\n"
        "            except OSError as e:\n"
        "                print(f'could not save checkpoint {it} (attempt {attempt + 1}/3): {e}', flush=True)\n"
        "                time.sleep(60)\n"
        "\n"
        "    def _save_model(self, epoch, it):\n",
    )

    replace_once(
        trainer,
        "                    'optimD': self.optimizer_D.state_dict()}, optimizer_path) ## TODO: Save the schedulers",
        "                    'optimD': self.optimizer_D.state_dict()}, optimizer_path + '.tmp') ## TODO: Save the schedulers\n"
        "        os.replace(optimizer_path + '.tmp', optimizer_path)  # last and atomic: marks a complete checkpoint",
    )

    cfg = yaml.safe_load((repo / "configs/RNN_Swin_4.yaml").read_text())
    train, val = cfg["datasets"]["train"], cfg["datasets"]["val"]
    train["dataroot_gt"] = train["dataroot_lq"] = str(Path(args.reds_train).resolve())
    val["dataroot_gt"], val["dataroot_lq"] = str(Path(args.reds_val_gt).resolve()), str(
        Path(args.reds_val_lq).resolve()
    )
    train["texture_template"] = val["texture_template"] = str(Path(args.noise).resolve())
    train["num_worker_per_gpu"] = args.workers
    cfg["train_visualization_iter"] = (
        1000  # upstream 100: ~1.2 MB per image, 1200 images per run on a shared quota
    )
    (repo / "configs/RNN_Swin_4_kuma.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("patched", repo)


if __name__ == "__main__":
    main()
