import argparse
from pathlib import Path
from utils import set_device

def parse_option():
    parser = argparse.ArgumentParser('argument for training')

    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--device', default='cuda:0', type=str)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--model_backbone', default='vit_b_16', type=str, 
                        choices=['resnet18', 'resnet34', 'resnet50', 
                                 'efficientnetv2', 'vit_b_16', 'convnext_b'])
    parser.add_argument('--optimizer', default='adam', type=str, choices=['sgd','adam'])
    parser.add_argument('--lr', default=3e-5, type=float)
    parser.add_argument('--num_epochs', default=50, type=int)
    parser.add_argument('--output_dir', default='result/', type=str)

    parser.add_argument(
        '--dataset',
        default='cub200',
        type=str,
        choices=['cub200', 'aircraft', 'mammal', 'insect_mini'],
    )
    parser.add_argument('--uncertainty', default='margin', type=str,  choices=['ent', 'max_conf', 'margin'])
    parser.add_argument('--num_rounds', default=6, type=int)
    parser.add_argument('--budget', default=100, type=int)
    parser.add_argument('--cost_weak', default=0.02, type=float,
                        help='Annotation cost for VLM-Weak and VLM-Full. Human-Full cost is fixed to 1.0.')
    parser.add_argument('--cost_human_weak', default=0.1, type=float,
                        help='Human-Weak annotation cost used when --no_vlm_labels is active.')
    parser.add_argument('--transition_matrix_smoothing_alpha', default=0.1, type=float,
                        help='Linear matrix smoothing alpha: T=(1-alpha)T_raw+alpha*U. Use 0 to disable.')
    parser.add_argument(
        '--transition_matrix_source',
        default='round0',
        choices=['round0', 'oracle_train'],
        help=(
            'Samples used to estimate T. round0 is the budget-fair protocol; '
            'oracle_train uses all hidden training labels and is diagnostic only.'
        ),
    )
    parser.add_argument(
        '--round0_selection_seed',
        default=17,
        type=int,
        help='Seed used to select the fixed three-Human-Full-per-class Round 0 set.',
    )
    parser.add_argument('--no_transition_matrix', action='store_true',
                        help='Disable forward correction and train weak labels with cross entropy.')
    parser.add_argument('--no_vlm_labels', action='store_true',
                        help='Ignore Gemini/VLM label files. Weak labels fall back to ground truth; AI-Full is unavailable.')
    parser.add_argument('--no_ai_full', action='store_true',
                        help='Disable AI-Full actions while keeping AI-Weak labels available.')
    parser.add_argument(
        '--ai_full_to_weak_mode',
        default='none',
        choices=['none', 'shared_tweak', 'mapped_tweak'],
        help=(
            'Optionally map each VLM-Full prediction to its superclass and also '
            'train it in the weak head. shared_tweak applies the Round-0 T_weak '
            'estimated from VLM-Weak predictions; mapped_tweak estimates a separate '
            'Round-0 T_full_to_weak from mapped VLM-Full predictions.'
        ),
    )
    parser.add_argument('--resume', action='store_true',
                        help='Resume from output_dir/checkpoints/latest.pt when available.')
    parser.add_argument('--round0_full_path', default=None, type=str,
                        help='Optional shared .npy file containing the Round-0 Human-Full indices. '
                             'All compared runs should use the same file.')

    args = parser.parse_args()

    if not 0 <= args.transition_matrix_smoothing_alpha < 1:
        raise ValueError("--transition_matrix_smoothing_alpha must be in [0, 1).")
    if args.round0_selection_seed < 0:
        raise ValueError("--round0_selection_seed must be non-negative.")
    if args.no_transition_matrix and args.transition_matrix_source != 'round0':
        raise ValueError(
            "--transition_matrix_source is only meaningful when transition "
            "correction is enabled."
        )
    if not 0 < args.cost_weak <= 1:
        raise ValueError("--cost_weak must be in (0, 1].")
    if not 0 < args.cost_human_weak <= 1:
        raise ValueError("--cost_human_weak must be in (0, 1].")
    if args.ai_full_to_weak_mode != 'none' and args.no_ai_full:
        raise ValueError(
            "--ai_full_to_weak_mode requires AI-Full labels; remove --no_ai_full."
        )
    if args.ai_full_to_weak_mode != 'none' and args.no_vlm_labels:
        raise ValueError(
            "--ai_full_to_weak_mode requires VLM labels; remove --no_vlm_labels."
        )
    if args.ai_full_to_weak_mode != 'none' and args.no_transition_matrix:
        raise ValueError(
            "--ai_full_to_weak_mode is defined for the T experiments and cannot "
            "be combined with --no_transition_matrix."
        )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    args.device = set_device(args)

    if args.dataset =='cub200':
        args.num_classes, args.num_super_classes = 200, 70
        args.image_size = 224
    elif args.dataset == 'aircraft':
        args.num_classes, args.num_super_classes = 100, 30
        args.image_size = 224
    elif args.dataset == 'mammal':
        args.num_classes, args.num_super_classes = 246, 64
        args.image_size = 224
    elif args.dataset == 'insect_mini':
        args.num_classes, args.num_super_classes = 190, 17
        args.image_size = 224

    return args
