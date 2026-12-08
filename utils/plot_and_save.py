import matplotlib.pyplot as plt
import pickle

def _plot_metric_curve(save_dir, history, metric_name, config):
    """
    Generic helper to plot train/val/ema/test curves for a specific metric.
    """
    title, ylabel, log_scale = config
    
    # Construct keys based on standard naming convention: {phase}_{modal}_{metric}
    keys = {
        'train': f"train_{metric_name}",
        'val': f"val_{metric_name}",
        'ema': f"ema_val_{metric_name}",
        'test': f"test_{metric_name}"
    }

    # Check if any data exists for this metric
    if not any(k in history and history[k] for k in keys.values()):
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 1. Plot Train
    if keys['train'] in history:
        epochs, vals = zip(*history[keys['train']])
        ax.plot(epochs, vals, 'b-', label='Train', linewidth=2, alpha=0.8)

    # 2. Plot Val
    if keys['val'] in history:
        epochs, vals = zip(*history[keys['val']])
        ax.plot(epochs, vals, 'o-', color='orange', label='Val', linewidth=2, markersize=6, alpha=0.9)

    # 3. Plot EMA Val
    if keys['ema'] in history:
        epochs, vals = zip(*history[keys['ema']])
        ax.plot(epochs, vals, 's--', color='green', label='Val (EMA)', linewidth=2, markersize=5, alpha=0.9)

    # 4. Plot Test Point
    if keys['test'] in history and history[keys['test']]:
        # Test is usually a single point per epoch (or just the final one)
        t_epoch, t_val = history[keys['test']][-1] 
        ax.axhline(y=t_val, color='red', linestyle='--', alpha=0.5)
        ax.scatter([t_epoch], [t_val], color='red', marker='*', s=200, zorder=10, 
                   label=f'Test: {t_val:.4f}', edgecolors='black')

    # Formatting
    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    if log_scale:
        ax.set_yscale('log')
    
    full_title = f"{title}"
    ax.set_title(full_title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Special handling for correlations to keep range reasonable
    if 'pearson' in metric_name or 'r2' in metric_name:
        current_ylim = ax.get_ylim()
        ax.set_ylim([max(-0.1, current_ylim[0]), min(1.05, current_ylim[1])])

    plt.tight_layout()
    plt.savefig(f"{save_dir}/{title}.png", dpi=200, bbox_inches='tight')
    plt.close()

def _get_config(metric_name):
    if metric_name == 'total_loss':
        return ('Total Loss', 'Loss', False)
    elif metric_name == 'pearson_corr':
        return ('Pearson Correlation', 'Correlation', False)
    elif metric_name == 'loss_n2b':
        return ('Neural -> Behavior Mapping Loss', 'Loss', False)
    elif metric_name == 'loss_b2n':
        return ('Behavior -> Neural Mapping Loss', 'Loss', False)
    elif metric_name == 'loss_decoding':
        return ('Behavior Decoding Loss (Neural Latents -> Behavior)', 'Loss', False)
    else:
        parts = metric_name.split('_')
        assert parts[-1] == 'b' or parts[-1] == 'n', f"Metrics must end with 'b' or 'n', get {metric_name}"
        modal = 'Behavior' if parts[-1] == 'b' else "Neural"
        name = ' '.join(parts[:-1]).title()
        return (f'{modal} {name}', 'Loss', False)
    

def plot_losses(save_dir, metrics_tracker, kl_weight, metrics_list, logger):
    """
    Automatically plots all available metrics in the tracker for both neural and behavior modals.
    """
    history = metrics_tracker.metrics
    
    # Configuration: metric_name -> (Display Title, Y-Label, Log Scale)

    plot_configs = {
        v: _get_config(v) for v in metrics_list
    }
    # plot_configs = {
    #     'total_loss':    ('Total Loss', 'Loss', True),
    #     'recon_loss':    ('Reconstruction Loss', 'Loss', True),
    #     'kl_loss':       ('KL Divergence', 'Nats', True),
    #     'behavior_loss': ('Behavior Decoding Loss', 'MSE', True),
    #     'pearson_corr':  ('Pearson Correlation', 'Correlation', False),
    #     'mse':           ('MSE', 'Mean Squared Error', True),
    #     'mae':           ('MAE', 'Mean Absolute Error', True),
    #     'rmse':          ('RMSE', 'Root Mean Squared Error', True),
    #     'r2':            ('R² Score', 'R²', False),
    # }

    # modals = ['neural', 'behavior']
    
    # for modal in modals:
    for metric, config in plot_configs.items():
        # Skip KL if weight is 0
        if 'kl_loss' in metric and kl_weight <= 0:
            continue
        
        _plot_metric_curve(save_dir, history, metric, config)

    logger.info(f"Saved metric plots to {save_dir}/")


def save_loss_data(save_dir, metrics_tracker, test_metrics, use_behavior_decoding, logger):
    """
    Saves the full metric history to a pickle file and generates a readable text summary.
    """
    # 1. Save raw data (simple dump of the tracker's dictionary)
    data_path = f"{save_dir}/loss_data.pkl"
    payload = {
        "history": metrics_tracker.metrics,
        "test_metrics": test_metrics,
        "config_info": {
            "use_behavior_decoding": use_behavior_decoding
        }
    }
    with open(data_path, 'wb') as f:
        pickle.dump(payload, f)
    logger.info(f"Saved raw loss data to {data_path}")

    # 2. Generate Text Summary
    summary_path = f"{save_dir}/training_summary.txt"
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write(" TRAINING SUMMARY \n")
        f.write("=" * 60 + "\n\n")
        
        # Determine epochs based on a common metric
        epochs = len(metrics_tracker.metrics.get('train_total_loss', []))
        f.write(f"Total Epochs: {epochs}\n")
        f.write(f"Behavior Decoding: {use_behavior_decoding}\n\n")

        # Iterate over Neural and Behavior keys in test_metrics
        # Expecting test_metrics keys like 'neural_mse', 'behavior_r2', etc.
        f.write(f"--- Modal Test Results ---\n")
        
        # categorize for cleaner printing
        losses = {k: v for k, v in test_metrics.items() if 'loss' in k}
        metrics = {k: v for k, v in test_metrics.items() if 'loss' not in k}
        
        if losses:
            f.write("  Losses:\n")
            for k, v in sorted(losses.items()):
                if '_n' in k:
                    modal_name = k.replace("_n", " Neural").title()
                elif '_b' in k:
                    modal_name = k.replace("_b", " Behavior").title()
                
                clean_name = modal_name.replace("_", " ").title()
                f.write(f"    {clean_name:<20}: {v:.6f}\n")
        
        if metrics:
            f.write("  Metrics:\n")
            for k, v in sorted(metrics.items()):
                if '_n' in k:
                    modal_name = k.replace("_n", " Neural").title()
                elif '_b' in k:
                    modal_name = k.replace("_b", " Behavior").title()
                
                clean_name = modal_name.replace("_", " ").title()
                f.write(f"    {clean_name:<20}: {v:.6f}\n")
        f.write("\n")

    logger.info(f"Saved text summary to {summary_path}")