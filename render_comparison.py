"""Train and export the comparison directly, without opening Jupyter."""
import argparse
from datetime import datetime
from pathlib import Path

from racing_lab import (Config, Track, Renderer, train_expert, compare,
                        render_video, save_plots, environment_report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview-only', action='store_true')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--playback-speed', type=float, default=4.)
    args = parser.parse_args()
    cfg = Config(fps=args.fps, playback_speed=args.playback_speed)
    cfg.validate()
    out = Path(__file__).resolve().parent / 'outputs' / datetime.now().strftime('two_lane_%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    print('Output:', out, flush=True)
    environment_report(cfg, out/'environment.json')
    track = Track(cfg.segments)
    expert, _, _, report = train_expert(track, cfg, out)
    print('Green preparation:', report, flush=True)
    if not report['ready']:
        raise RuntimeError('Green needs more practice before comparison. See expert_report.json.')
    results, _ = compare(track, cfg, expert, out)
    save_plots(results, out)
    left, right = results['no_sharing'], results['sharing']
    renderer = Renderer(track)
    duration = max(left.duration, right.duration)
    for name, now in [('start',0.), ('racing',duration*.4), ('finish',duration)]:
        renderer.comparison(left,right,now).save(out/f'preview_{name}.png')
    print('Previews ready:', out, flush=True)
    if not args.preview_only:
        render_video(out/'04_side_by_side.mp4',duration,
                     lambda now: renderer.comparison(left,right,now),cfg,
                     lambda message: print(message,flush=True))
    print('Completed:', out, flush=True)


if __name__ == '__main__':
    main()
