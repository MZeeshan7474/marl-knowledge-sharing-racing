"""Fast tests; does not require a GPU or encode full movies."""
import tempfile
import unittest
from itertools import combinations
from unittest.mock import patch
from pathlib import Path
import numpy as np
from racing_lab import (ACTIONS, N_STATES, Agent, Config, Track, transition,
                        evaluate, run_session, compare, Renderer, export_all)


class RacingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(segments=60, expert_laps=2, comparison_laps=2,
                          replay_updates=4, share_every_steps=6)
        self.track = Track(self.cfg.segments)

    def test_dynamics_are_identity_and_training_independent(self):
        for segment in range(self.track.n):
            for offset in range(-3,4):
                state = self.track.state(segment,offset)
                self.assertTrue(0 <= state < N_STATES)
                for action in range(len(ACTIONS)):
                    a = transition(self.track,self.cfg,segment,offset,action)
                    b = transition(self.track,self.cfg,segment,offset,action)
                    self.assertEqual(a,b)
                    self.assertTrue(-3 <= a[1] <= 3)
                    self.assertGreater(a[3],0)
                    self.assertLess(a[2],0)

    def test_real_td_update_and_immutable_evaluation(self):
        agent=Agent(100,self.cfg)
        before=agent.q.copy()
        log=run_session(self.track,self.cfg,{'green':agent},2,'test',expert_training=True)
        self.assertFalse(np.array_equal(agent.q,before))
        self.assertEqual(len(log.metrics),2)
        saved=agent.q.copy()
        a=evaluate(self.track,self.cfg,agent.q)
        b=evaluate(self.track,self.cfg,agent.q)
        self.assertEqual(a,b)
        np.testing.assert_array_equal(agent.q,saved)

    def test_matched_budgets_and_no_future_peer_data(self):
        expert=Agent(50,self.cfg)
        run_session(self.track,self.cfg,{'green':expert},2,'train',expert_training=True)
        with tempfile.TemporaryDirectory() as tmp:
            results,models=compare(self.track,self.cfg,expert,Path(tmp))
        a,b=results['no_sharing'],results['sharing']
        self.assertFalse(a.messages)
        self.assertTrue(b.messages)
        for car in ('green','red','blue'):
            self.assertEqual(a.initial[car],b.initial[car])
            self.assertEqual(a.budgets[car]['td_updates'],b.budgets[car]['td_updates'])
            self.assertEqual(len(a.events[car]),120)
            self.assertEqual(len(b.events[car]),120)
        self.assertEqual(a.grid,b.grid)
        np.testing.assert_array_equal(models['no_sharing']['green'].q,expert.q)
        np.testing.assert_array_equal(models['sharing']['green'].q,expert.q)
        self.assertGreater(b.budgets['red']['shared_updates'],0)
        for msg in b.messages:
            if msg['sender']!='green':
                known=[e for e in b.events[msg['sender']] if e['t1'] <= msg['time_s']]
                self.assertGreaterEqual(len(known),msg['transitions'])

    def test_reproducible_training(self):
        aa,bb=Agent(333,self.cfg),Agent(333,self.cfg)
        a=run_session(self.track,self.cfg,{'green':aa},2,'same',expert_training=True)
        b=run_session(self.track,self.cfg,{'green':bb},2,'same',expert_training=True)
        self.assertEqual(a.events,b.events)
        np.testing.assert_array_equal(aa.q,bb.q)

    def test_rendering_and_greedy_reference(self):
        a=Agent(42,self.cfg)
        log=run_session(self.track,self.cfg,{'green':a},2,'train',expert_training=True)
        renderer=Renderer(self.track)
        im=renderer.training(log,log.duration)
        self.assertEqual(im.size,(1920,1080))
        self.assertTrue(renderer.snapshot(log,'green',log.duration)['done'])

    def test_traffic_clearance_waits_and_passing(self):
        cfg = Config(segments=180, comparison_laps=2, replay_updates=1)
        track = Track(cfg.segments)
        track.turn[:] = 0
        agents = {c: Agent(i, cfg) for i,c in enumerate(('green','red','blue'))}
        # Deliberately put faster cars behind a slow leader. They request their
        # current lane; the controller must route around moving and stopped cars.
        for car, speed in [('green',6.),('red',14.),('blue',10.)]:
            action = ACTIONS.index((0,speed))
            agents[car].action = lambda state, epsilon, a=action: a
        log = run_session(track,cfg,agents,2,'traffic test',traffic=True)
        renderer = Renderer(track)
        self.assertTrue(any(e['offset'] != e['next_offset']
                            for rows in log.events.values() for e in rows))
        self.assertLess(log.events['red'][-1]['t1'],log.events['green'][-1]['t1'])
        for now in np.arange(0,log.duration+.05,.05):
            snaps = [renderer.snapshot(log,c,now) for c in log.cars]
            for a,b in combinations(snaps,2):
                self.assertGreater(np.linalg.norm((a['pos']-b['pos'])/renderer.stretch)/renderer.scale,2.8)
        for car in log.cars:
            self.assertEqual(log.budgets[car]['environment_steps'],360)
            for e in log.events[car]:
                self.assertAlmostEqual(e['drive_start']-e['t0'],e['traffic_wait_s'])
                self.assertIn(e['next_offset'],(-2,2))
            self.assertAlmostEqual(sum(r['lap_time_s'] for r in log.rows(car)),
                                   log.events[car][-1]['t1'])
            end=log.events[car][-1]
            self.assertEqual(end['offset'],end['next_offset'])
            expected=renderer.screen(track.position(end['next_segment'],end['next_offset']))
            for now in (end['t1'],log.duration+60):
                snap=renderer.snapshot(log,car,now)
                np.testing.assert_allclose(snap['pos'],expected)
                self.assertEqual(snap['finish_time_s'],end['t1'])
                self.assertEqual(snap['speed'],0.)
                self.assertAlmostEqual(snap['angle'],renderer.snapshot(log,car,end['t1']-1e-6)['angle'])
        first=min(log.cars,key=lambda c:log.events[c][-1]['t1'])
        stopped=log.events[first][-1]
        passes=[e for c in log.cars if c!=first for e in log.events[c]
                if e['drive_start']>stopped['t1'] and e['next_segment']==stopped['next_segment']]
        self.assertTrue(passes, 'A still-running car must pass a finished car')
        self.assertTrue(all(e['next_offset']!=stopped['next_offset'] for e in passes))

    def test_traffic_deterministic_and_live_positions(self):
        logs=[]
        for _ in range(2):
            agents={c:Agent(i,self.cfg) for i,c in enumerate(('green','red','blue'))}
            logs.append(run_session(self.track,self.cfg,agents,2,'traffic',traffic=True))
        self.assertEqual(logs[0].events,logs[1].events)
        renderer=Renderer(self.track)
        checked=0
        for car in logs[0].cars:
            event=next((e for e in logs[0].events[car] if e['traffic_wait_s']>0),None)
            if event is None:
                continue
            checked+=1
            snap=renderer.snapshot(logs[0],car,event['t0']+event['traffic_wait_s']/2)
            np.testing.assert_allclose(snap['pos'],renderer.screen(
                self.track.position(event['segment'],event['offset'])))
            self.assertEqual(snap['speed'],0.)
        self.assertGreater(checked,0)

    def test_speed_cap_including_diagonal_lane_changes(self):
        cfg=Config(segments=60,comparison_laps=1,replay_updates=1,max_speed_mps=7.)
        track=Track(cfg.segments)
        agents={c:Agent(i,cfg) for i,c in enumerate(('green','red','blue'))}
        log=run_session(track,cfg,agents,1,'speed test',traffic=True)
        for events in log.events.values():
            for e in events:
                distance=np.linalg.norm(track.position(e['next_segment'],e['next_offset'])-
                                        track.position(e['segment'],e['offset']))
                self.assertLessEqual(e['speed_mps'],cfg.max_speed_mps)
                self.assertLessEqual(distance/e['drive_dt'],cfg.max_speed_mps+1e-9)

    def test_export_omits_full_story(self):
        agent=Agent(42,self.cfg)
        log=run_session(self.track,self.cfg,{'green':agent},1,'train',expert_training=True)
        with tempfile.TemporaryDirectory() as tmp, patch('racing_lab.render_video',
                side_effect=lambda path,*args:Path(path)) as render, patch('racing_lab.concatenate_videos') as concat:
            paths=export_all(self.track,self.cfg,log,[],{'total_practice_laps':1},
                             {'no_sharing':log,'sharing':log},tmp,progress=None)
            concat.assert_not_called()
            self.assertNotIn('full_story',paths)
            self.assertEqual([call.args[0].name for call in render.call_args_list],
                             ['01_green_training.mp4','02_no_sharing.mp4','03_with_sharing.mp4','04_side_by_side.mp4'])

    def test_delivery_counter_excludes_future_messages(self):
        agent=Agent(5,self.cfg)
        log=run_session(self.track,self.cfg,{'green':agent},1,'counter',expert_training=True)
        log.messages=[{'time_s':2.,'transitions':60},{'time_s':2.,'transitions':60},
                      {'time_s':5.,'transitions':20}]
        self.assertEqual(Renderer.delivered_transitions(log,0.),0)
        self.assertEqual(Renderer.delivered_transitions(log,2.),120)
        self.assertEqual(Renderer.delivered_transitions(log,4.99),120)
        self.assertEqual(Renderer.delivered_transitions(log,5.),140)

    def test_enlarged_track_fits_box(self):
        renderer=Renderer(Track(180))
        pts=renderer.screen(renderer.track.xy)
        margin=(renderer.road_width+13)/2
        self.assertGreater(pts[:,0].min()-margin,22)
        self.assertLess(pts[:,0].max()+margin,938)
        self.assertGreater(pts[:,1].min()-margin,302)
        self.assertLess(pts[:,1].max()+margin,802)


if __name__=='__main__':
    unittest.main()
