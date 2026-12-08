"""Verify an exported run's video and sampled car clearance from saved telemetry."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from racing_lab import Track, Renderer, RunLog


def sprite_envelope(snap, renderer):
    """Conservative rotated rectangle around body, wheels, and shadow (not recovery halo)."""
    size=round(max(17,int(min(4.,renderer.track.ds*1.6)*renderer.scale*1.2))*renderer.VISUAL_ENLARGEMENT)
    forward=np.array([np.cos(snap['angle']),np.sin(snap['angle'])])
    lateral=np.array([-forward[1],forward[0]])
    corners=np.array([snap['pos']+size/72*(along*forward+across*lateral)
                      for along,across in [(-22,-18),(-22,19),(22,19),(22,-18)]])
    return corners,(forward,lateral)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--skip-video', action='store_true',
                        help='Verify saved telemetry while the video is still encoding.')
    args = parser.parse_args()
    folder = args.folder
    config = json.loads((folder/'environment.json').read_text())['config']
    track = Track(config['segments'])
    renderer = Renderer(track)
    results = {}
    for condition in ('no_sharing','sharing'):
        audit=json.loads((folder/condition/'audit.json').read_text())
        log=RunLog(condition,['green','red','blue'],config['comparison_laps'],track)
        log.traffic=True
        log.grid=audit['starting_grid']
        for car in log.cars:
            with (folder/condition/f'{car}_telemetry.csv').open(newline='') as stream:
                for row in csv.DictReader(stream):
                    event={k:v if k=='car' else float(v) for k,v in row.items()}
                    for key in ('step','segment','next_segment','offset','next_offset','action','crash'):
                        event[key]=int(event[key])
                    log.events[car].append(event)
        minimum=float('inf')
        minimum_sprite_gap=float('inf')
        maximum_speed=0.
        for car,events in log.events.items():
            for e in events:
                distance=np.linalg.norm(track.position(e['next_segment'],e['next_offset'])-
                                        track.position(e['segment'],e['offset']))
                maximum_speed=max(maximum_speed,float(distance/e['drive_dt']))
                assert e['speed_mps']<=config['max_speed_mps']+1e-9
                assert distance/e['drive_dt']<=config['max_speed_mps']+1e-9
            last=events[-1]
            expected=renderer.screen(track.position(last['next_segment'],last['next_offset']))
            for now in (last['t1'],log.duration+60):
                snap=renderer.snapshot(log,car,now)
                np.testing.assert_allclose(snap['pos'],expected)
                assert snap['finish_time_s']==last['t1']
                assert snap['speed']==0.
        times=np.unique(np.r_[np.arange(0,log.duration,.1),
                              [e['drive_start']+e['drive_dt']/2
                               for rows in log.events.values() for e in rows]])
        for now in times:
            snaps=[renderer.snapshot(log,c,now) for c in log.cars]
            for a,b in combinations(snaps,2):
                separation=float(np.linalg.norm((a['pos']-b['pos'])/renderer.stretch)/renderer.scale)
                minimum=min(minimum,separation)
                assert separation>2.8, (condition,now,separation)
                box_a,axes_a=sprite_envelope(a,renderer)
                box_b,axes_b=sprite_envelope(b,renderer)
                gaps=[]
                for axis in axes_a+axes_b:
                    pa,pb=box_a@axis,box_b@axis
                    gaps.append(max(pb.min()-pa.max(),pa.min()-pb.max()))
                gap=max(gaps)
                minimum_sprite_gap=min(minimum_sprite_gap,float(gap))
                assert gap>0., ('Enlarged sprite envelopes overlap',condition,now,gap)
        results[condition]={
            'sample_times_checked':len(times),
            'minimum_center_separation_m':minimum,
            'minimum_sprite_envelope_gap_px':minimum_sprite_gap,
            'maximum_actual_path_speed_mps':maximum_speed,
            'finished_cars_remain_at_final_positions':True,
            'traffic_wait_s':{c:sum(e['traffic_wait_s'] for e in log.events[c]) for c in log.cars},
            'lane_changes':{c:sum(e['offset']!=e['next_offset'] for e in log.events[c]) for c in log.cars}}
    if not args.skip_video:
        with imageio.get_reader(str(folder/'04_side_by_side.mp4')) as reader:
            frames=reader.count_frames()
            meta=reader.get_meta_data()
            assert list(meta['size'])==config['video_size']
            assert abs(meta['fps']-config['fps'])<.01
            for index in (0,frames//2,frames-1):
                assert reader.get_data(index).shape==(config['video_size'][1],config['video_size'][0],3)
            results['video']={'frames':frames,'fps':meta['fps'],'size':meta['size'],
                              'duration_s':frames/meta['fps'],'decoded_start_middle_end':True}
    notebook=json.loads((Path(__file__).parent/'Racing_Knowledge_Sharing.ipynb').read_text())
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),'notebook','exec')
    exec(''.join(notebook['cells'][4]['source']),{})
    results['notebook_code_compiles_and_imports']=True
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
