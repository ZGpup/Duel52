"""ReBeL (Brown et al. 2020) for Duel 52: depth-limited CFR over public belief states with a
learned PBS value net, trained by self-play. ``python -m duel52.rebel --help``.

Layout: ``config`` (rebel's keys, TOML) · ``worlds`` / ``tree`` / ``cfr`` / ``search`` (one
solve) · ``valuenet`` (the PBS value net, TorchScript checkpoints) · ``duel`` / ``leduc``
(game adapters) · ``selfplay`` (episodes and the test-time agent) · ``replay`` / ``actor`` /
``trainer`` (the training loop) · ``evaluate`` (the AlphaZero match and the analysis corpus).
"""
