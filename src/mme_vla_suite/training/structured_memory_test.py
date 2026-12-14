from mme_vla_suite.training import config as cfg
from mme_vla_suite.training.structured_memory import StructuredWeightLoader, configure, is_hybrid, reader_frozen


def test_gps_vla_configs_get_the_training_recipe():
    for name in cfg.GPS_VLA_CONFIGS:
        raw = cfg.get_config(name)
        c = configure(raw)
        assert is_hybrid(raw) and not reader_frozen(raw)
        assert isinstance(c.weight_loader, StructuredWeightLoader)
        assert c.weight_loader.params_path.endswith("pi05_base/params")
        assert c.weight_loader.new_modules == ("mem_encoder", "concept_reader", "goal_cell_head")
        assert (c.lr_schedule.warmup_steps, c.lr_schedule.peak_lr, c.lr_schedule.decay_steps,
                c.lr_schedule.decay_lr) == (6500, 5e-5, 130000, 1e-6)
        assert c.save_interval == 1000 and c.keep_every == 10000 and c.ema_decay == 0.999


def test_generated_data_shares():
    c = cfg.get_config("gps_vla")
    assert len(c.extra_dataset_paths) == 4 and abs(sum(c.extra_dataset_fractions) - 0.35) < 1e-9
    assert cfg.get_config("gps_vla_1x").extra_dataset_paths == ()


def test_const_lr_env_overrides_the_schedule_only_when_set(monkeypatch):
    monkeypatch.delenv("MME_CONST_LR", raising=False)
    c = configure(cfg.get_config("gps_vla"))
    assert (c.lr_schedule.warmup_steps, c.lr_schedule.peak_lr, c.lr_schedule.decay_lr) == (6500, 5e-5, 1e-6)
    monkeypatch.setenv("MME_CONST_LR", "1e-5")
    c = configure(cfg.get_config("gps_vla"))
    assert (c.lr_schedule.warmup_steps, c.lr_schedule.peak_lr, c.lr_schedule.decay_lr) == (1, 1e-5, 1e-5)
    assert c.lr_schedule.decay_steps == c.num_train_steps
