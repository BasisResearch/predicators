"""Contains global, immutable settings.

Anything that varies between runs should be a command-line arg
(args.py).
"""

import os
from collections import defaultdict
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

# Working directory at process start. run_python's exec window chdirs
# into the agent sandbox (see agent_sdk/tools/python_exec.py), so any
# consumer that resolves a RELATIVE CFG path at call time must anchor
# it here rather than on os.getcwd() - first observed on the fan
# domain's relative rollout track path, which a sim.fit invoked inside
# run_python would fail to find, silently falling back to per-step
# scoring. This module is imported at process start, before any agent
# session (and therefore any sandbox chdir) can exist.
LAUNCH_CWD = os.path.abspath(os.getcwd())


class GlobalSettings:
    """Unchanging settings."""
    # global parameters
    num_train_tasks = 50
    num_test_tasks = 50
    # Perform online learning for this many cycles or until this many
    # transitions have been collected, whichever happens first.
    num_online_learning_cycles = 10
    online_learning_max_transitions = float("inf")
    online_learning_early_stopping = False
    # When True, the online loop tests only the final model (last cycle or
    # the early-stopping cycle). The pre-loop test is governed separately
    # by skip_initial_test.
    skip_test_until_last_ite_or_early_stopping = False
    # When True, skip only the pre-loop (cycle-0) test that evaluates the
    # offline-learned model before any online learning. Per-cycle testing is
    # unaffected, so the learning-progression curve is still measured; only
    # the (usually predictable) evaluation of the uncalibrated initial model
    # is saved.
    skip_initial_test = False
    # just for plotting
    online_learning_early_stopping_by_test_solve_rate = False
    # Test-driven early stopping fires only after this many CONSECUTIVE
    # test phases solved every test task. With a small test set a single
    # perfect phase can be one lucky rollout of a stochastic
    # environment; requiring more phases turns the criterion into
    # evidence of reliability. The streak is re-seeded from the saved
    # per-cycle test results on --auto_resume, so a timeout/relaunch
    # continues the count. Only read when
    # online_learning_early_stopping_by_test_solve_rate is True.
    online_learning_early_stopping_consecutive_perfect_tests = 1
    # When True, every interaction request in the cycle (not just the first
    # per task) must succeed before early stopping is triggered. Catches
    # "lucky single-sample" successes that mask a buggy learned model.
    online_learning_early_stopping_require_all_attempts = False
    # ── Continual protocol (docs/protocol/design.md) ─────────────
    # "phased": today's explore/learn/test loop. "continual": one run per
    # env plays its levels in order; every env step is counted, resets
    # are counted separately, the sandbox is free, and the scorecard is
    # the result. Selected on the command line; the phased loop is
    # untouched when it is off.
    experiment_protocol = "phased"
    # Level order: the env's train tasks then its test tasks (4.1).
    continual_levels = "train_then_test"
    # Whether the agent may reset a test level (4.6). Off by default: a
    # test level is one shot, so GAME_OVER on it ends the level as lost
    # and, under the no-skipping rule, the run. Train levels always
    # allow resets.
    continual_allow_test_resets = False
    # Whether give_up is refused on a training level. A training level can
    # always be reset (one step), and a reset keeps every file and
    # recording, so giving up there forfeits the test levels over a level
    # the agent can still retry: round fixes_r17's Fan seed 0 gave up level
    # 1, sure that its switches could only turn fans on, with 8,575 steps
    # and 45 hours left, while seed 1 turned the same switches off.
    continual_refuse_training_give_up = False
    # Whether that refusal ends by saying that steps spent waiting for the
    # run to end add no recording and test no idea, in place of "the run
    # ends by itself when its steps or time run out". Camera round EC2's
    # cabinet seed 0 read the old sentence as leave to idle: after the
    # refusal at step 11,168 it sent 64 Waits of 120 steps, 7,582 steps,
    # with the note "idling to use up the step budget".
    continual_give_up_refusal_no_idle = False
    # Whether the from-assets prompts tell the agent to send a step that a
    # level cannot undo only as the first lines of a whole plan rehearsed to
    # the goal, in place of "choose it to exercise what this level combines"
    # and "make a measurement step only with parts some winning plan uses".
    # A step that only measures stays allowed as the start of such a plan,
    # and no step is required. Camera round EC2's Balloons seeds 0 and 1
    # followed the old text: each freed one weak balloon first as a "safe
    # measurement", with no plan that won in any draw, and that release
    # left no order that could win.
    continual_whole_plan_first_step = False
    # Whether giving up on a test level first plays, once per run, the plan
    # that won the most draws of a rehearsal from where the level stands
    # (agent_sdk/last_try.py). The plan's own conditions stay on; the rules
    # that refuse a request do not apply. A win or a loss settles the level.
    # Otherwise the give-up is dropped and the agent goes on, and its next
    # give-up ends the run. The agent is not told before it gives up, and
    # the scorecard keeps the try (LevelCard.last_try).
    continual_last_try = False
    # Whether the agent plays that try itself, step by step, in place of the
    # harness playing the kept plan with no correction. The first give-up on
    # a test level that is still open is not taken: the agent hears that it
    # has one last try, and its next give-up ends the run. A request then
    # still needs its rehearsal and its conditions, and passes when no draw
    # loses the level or more draws win than lose; the checks on the win
    # share, on a plan the model cannot run, on a model in doubt, on a moving
    # start and on claims do not apply. Needs continual_last_try.
    continual_last_try_by_agent = False
    # Whether a request of that try runs however its rehearsal ends: the
    # rule on lost draws and the rules on what the draws say of the
    # conditions do not apply either. The request still needs its rehearsal
    # and its conditions. Giving up loses the level for certain, so a
    # rehearsal that loses is no reason to hold the last plan back: round
    # rgbd's Domino seed 1 had its last push refused at 13 lost draws of 16
    # and none won, and in a replay that push toppled the last domino (the
    # replay left out the level's final check of the chain). Needs
    # continual_last_try_by_agent.
    continual_last_try_any_plan = False
    # Pooled step cap per run: this many low-level steps per level,
    # summed over the run's levels (4.8). A guard, not a scoring term.
    continual_steps_per_level = 5000
    # Steps an episode may take before GAME_OVER, or None for no episode
    # horizon: the pooled cap is then the only step budget (4.3). None
    # since 2026-09-06: with the env's own horizon (busyboard 2000) three
    # of four busyboard test levels ended at step 2000 of their one
    # episode while 5000+ pooled steps sat unused, so on a level without
    # resets the horizon was a second, hidden cap. A number restores the
    # per-episode GAME_OVER (tests of that path, ablations); the phased
    # loop's `horizon` is not read here.
    continual_episode_horizon: Optional[int] = None
    # Where the continual agents are NOT allowed raw joint control, the
    # env_step tool (one action vector of the env's action space):
    # "all" (every level; no arm has the tool or reads of it, so skills
    # and Wait lines are the only ways to act), "test" (the tool is
    # refused on a test level, charging nothing), or "off" (allowed
    # everywhere). "all" since 2026-12-22: no rehearsal covers a raw
    # action, and in round es1 an agent drove by hand the test-level push
    # that the rehearsal gate had refused (Balloons seed 0). The run's
    # scorecard records the value.
    continual_raw_control_disallowed = "all"
    # Whether the model arm (agent_continual) must have a deployable
    # ./simulator.py before it may invoke a skill on a TEST level. On,
    # skills_invoke and skills_execute_plan refuse on a test level,
    # charging nothing, until the sandbox's simulator.py loads and
    # declares RESIDUAL_FEATURES (what the round's end needs to deploy
    # it; fitting stays the agent's call). Train levels stay free for
    # evidence collection, and env_step is not gated
    # (continual_raw_control_disallowed governs that). Off keeps modelling
    # advisory. The model-free arm has no model and is never gated.
    continual_require_model_on_test = False
    # Whether a model arm's skill requests on a TEST level wait for a
    # rehearsal on the joint belief: skills_invoke and skills_execute_plan
    # refuse, charging nothing, until sim.run has rehearsed, on the
    # belief_joint_draws joint draws from the current real observation, a
    # plan that starts with the request. Planning is meant to average over
    # the joint draws (docs/uncertainty/principled-belief.md); this holds
    # every real step of a test level to it. Wait requests, which command
    # no motion, pass; train levels stay free for evidence collection.
    # Needs belief_joint_draws > 0 and continual_uncertainty_decisions.
    continual_rehearsal_gate = False
    # Whether a raw action (env_step) may
    # move an arm joint only as far as the robot can in one step: twice
    # the joint's velocity limit over the step's simulated duration. The
    # engine's position controller reaches any target in one step, so a
    # raw jump sweeps the arm through whatever lies in its path at metres
    # per second. A larger move is refused before it is charged, and the
    # action space shows each joint's limit as max_change_per_step.
    # Skills plan their own paths and are not checked.
    continual_raw_step_limit = False
    # Whether a joint rehearsal's report counts the failing draws that end
    # the episode in GAME_OVER: the task's evaluator ends the episode on
    # them without counting it solved, as it ends a real episode that is
    # lost. A step rehearsed alone rarely reaches the goal, so its P-hat
    # is 0 whether it is safe or loses the level; this count tells the two
    # apart. The report also counts the draws that stopped at a failed
    # skill, so a step that runs in every draw reads as such.
    continual_rehearsal_game_over = False
    # Under the rehearsal gate on a test level, the largest share of a
    # request's rehearsal draws that may end the episode in GAME_OVER during
    # the request, or during the Wait lines that directly follow it in the
    # rehearsed plan (the scene keeps moving while the robot waits); a
    # request whose share is larger is refused, charging nothing. 0 lets
    # every rehearsed request through (the default).
    continual_rehearsal_game_over_gate = 0.0
    # Whether the rehearsal gate on a test level also refuses, charging
    # nothing, a request whose rehearsal has a draw that ends the episode
    # in GAME_OVER at any later line of its plan. Unlike
    # continual_rehearsal_game_over_gate this reads the whole plan: round
    # fixes_r34's Fan seed 2 ran a plan with a loss in 1 draw of 16, and
    # the real ball went off the edge. While the scene moves, a plan with
    # fewer lost draws than a rehearsal of Wait lines alone passes.
    continual_rehearsal_safe_plan = False
    # Whether the rehearsal gate on a test level also refuses, charging
    # nothing, a new plan while the belief sees a body moving: a rehearsal
    # from rest has an exact start, and one from a moving body starts from
    # a speed estimated from noisy frames. The lines of a plan already
    # running pass, as does a plan with fewer lost draws than a rehearsal
    # of Wait lines alone, and any plan once
    # continual_rehearsal_still_wait steps have run since the first
    # refusal, for a scene that never rests.
    continual_rehearsal_still_start = False
    continual_rehearsal_still_wait = 120
    # Whether such a new plan also passes when it wins in a larger share of
    # its draws than Wait lines alone do from the same observation. The
    # still start takes waiting as the safe choice, and with a motor on it
    # can be the losing one. The rehearsal of the Wait lines must show how
    # each draw ends, and continual_rehearsal_safe_plan still refuses a plan
    # with a lost draw.
    continual_moving_start_more_wins = False
    # Whether that refusal leaves out the bodies that move as one piece
    # with the object in the hand (BeliefFrame.carried): a load that sags
    # or creeps in the grasp never rests while it is held, so the Wait
    # lines the refusal asks for only let it sag further. With this on, a
    # new plan passes when such bodies are the only ones that move.
    continual_rehearsal_still_carried = False
    # Whether the rehearsal gate on a test level also refuses, charging
    # nothing, a request whose rehearsal stopped at a failed skill in more
    # than half of its draws: the model could not run the plan, so its
    # P-hat says nothing about what the plan does. Round bal2's Balance
    # seed 1 placed a beam after rehearsals in which every draw stopped at
    # the Place line, and the real beam fell. A rehearsal's report then
    # also says that the model cannot run the plan, apart from a plan that
    # runs and no draw wins.
    continual_rehearsal_runnable_plan = False
    # Whether, while the rehearsal gate applies, the harness rehearses a
    # request of Wait lines alone on the joint belief itself when the
    # agent did not, so the predictive check also scores what the model
    # says a waiting scene does. Needs continual_predictive_check. Round
    # bal2's Balance seed 1 waited 115 steps with a glued beam in the
    # gripper while its model held two loose blocks, and nothing compared
    # the two. Waits shorter than continual_wait_check_min_steps are not
    # rehearsed.
    continual_wait_check = False
    continual_wait_check_min_steps = 10
    # Whether, while the rehearsal gate applies, a motion request waits,
    # charging nothing, for a change of simulator.py after a real step
    # showed that the model's form is wrong: a predictive check whose
    # outcome no parameter value the belief allows comes near, or a
    # condition of the plan that held in every draw and failed in the real
    # step.
    continual_model_doubt_gate = False
    # Whether, while the rehearsal gate applies, a motion request waits,
    # charging nothing, for conditions on its own plan lines that its
    # rehearsal keeps: an expected outcome on its last motion line when no
    # draw of the rehearsal wins (the plan is a part of a longer one, so
    # nothing else scores its result), and a during-condition on a motion
    # line once a rehearsal of the session has shown a draw that ends the
    # episode in GAME_OVER. Round fc1's Fan seed 2 ran 13 switch calls on
    # rehearsals at P-hat 0, and nothing compared a call's result with
    # its rehearsal.
    continual_plan_conditions_required = False
    # The stricter form of continual_plan_conditions_required, which it
    # replaces while both are on. A motion request then waits, charging
    # nothing, on a test level and on a reset training level, until: its
    # last motion line carries an expected outcome and each of its motion
    # lines a during-condition; each condition it carries holds in at least
    # continual_condition_kept_share of all draws of its rehearsal (a draw
    # that does not reach the line counts as a failure); at least
    # continual_rehearsal_win_share of the draws that reach its expected
    # outcome go on to win the rehearsed plan; and a draw that fails during
    # the request breaks one of its conditions. A condition that passes is
    # enforced on the real step even when one draw broke it. Round mc1
    # accepted 35 of 77 test-level plan requests at P-hat 0, and 28% of the
    # accepted motion lines had no expected outcome.
    continual_plan_conditions_strict = False
    # Whether those stricter rules apply on test levels only. A reset
    # training level then asks for what continual_practise_after_reset says:
    # a model and a rehearsal, so an experiment passes once rehearsed, also
    # one the model expects to lose. With the rules on, a model that wrongly
    # rules out the winning plan refuses the experiment that would correct
    # it: round es2's Balloons seed 0 could not free one balloon to measure
    # its lift, because no draw went on to win. The rehearsal gate, the claim
    # check, continual_training_ready_gate and
    # continual_training_whole_plan_check do not change.
    continual_strict_conditions_test_only = False
    # Whether, under continual_plan_conditions_strict, the agent states the
    # complete expected outcome of every motion line, not of the last alone:
    # what the skill changes and what must stay true. The prompt asks for it,
    # a request with a motion line that has none is refused, and a rehearsal
    # from the current observation lists the facts all its draws agree on that
    # a line leaves out (agent_sdk/first_surprise.py). The agent still picks.
    # A real plan then always stops at the first line whose outcome does not
    # hold: neither the agent's stop_on_divergence nor an outcome that its own
    # rehearsal broke lets it run on. In return a test level no longer refuses
    # a request because an expected outcome holds in too few draws. The start
    # and during conditions and the rules on what could lose the level stay.
    continual_complete_outcomes = False
    # Whether the text on plan conditions also says to write a predicate for
    # the quantity the plan has the least margin on, true only near the
    # values the draws give it, and to check it before a step that cannot be
    # undone. Advice only: no request is refused for want of one. The
    # agents' own conditions were loose: in round es9's Fan runs they held
    # while the ball stopped centimetres from where every draw put it.
    continual_least_margin_prompt = False
    # Whether a rehearsal's report says, right under its headline, which
    # goal atoms do not hold when the draws end, in how many draws, and
    # where the draws leave the objects those atoms name: the features the
    # plan changes by more than the draws' starts differ, the largest change
    # first, with the draws the goal fails in apart from the others. All of
    # it comes from the goal atoms alone, so no domain has its own case.
    continual_rehearsal_goal_lines = False
    continual_condition_kept_share = 0.9
    continual_rehearsal_win_share = 0.75
    # Whether a test level then refuses only a request that could lose it.
    # The rule on the win share goes, and a missed goal is no failure; the
    # rules on the conditions stay, as does continual_rehearsal_safe_plan. In
    # place of the win share, below it, each draw of the rehearsal must show
    # how it ends: won, or with the scene at rest, or after
    # continual_rehearsal_still_wait steps of closing Wait lines. The agent
    # still sees P-hat and weighs it. A low share is doubt, and the refused
    # step was often the one that would reduce it. The texts that say a test
    # level allows no experiment change with it.
    continual_test_losses_only = False
    # Whether a motion request on a training level waits, charging
    # nothing, when the plan of its rehearsal from the current observation
    # wins in some draws and in fewer than continual_training_win_share of
    # them. A training win ends the level, and a test level allows no
    # experiment, so the model must be ready before the win. A plan no
    # draw wins is an experiment and passes, as does a request without a
    # rehearsal, and any plan once the run has used
    # continual_training_ready_step_share of its steps. Round es1's Domino
    # seed 2 won training in 296 steps at P-hat 0.81 and could not pass
    # the test gate; seeds 0 and 1 left training at 0.94 and 1.0 and won.
    continual_training_ready_gate = False
    continual_training_win_share = 0.9
    continual_training_ready_step_share = 0.5
    # Whether a won training level is held until one whole plan, the one that
    # won joined together or another, wins in a rehearsal from that level's
    # start state (training_check.py): in continual_training_win_share of the
    # draws, losing none. While it is held the agent can reset it, experiment
    # and fit again. The win and its step count stay as recorded; later steps
    # count against the run's budget.
    continual_training_whole_plan_check = False
    # The share of the run's steps after which such a hold ends without a
    # passing plan: real requests are then refused, and the next level opens
    # once the agent stops. It opens too when the agent's idle rounds run out.
    # The agent is told that no plan passed and the scorecard keeps it
    # (LevelCard.opened_unproven); no check of a test level changes. At 1.0
    # nothing but a passing plan ends the hold: a run whose steps, time or
    # idle rounds run out ends there, with the level won.
    continual_training_hold_step_share = 1.0
    # Whether the agent's texts leave out the two shares of the run's steps
    # above (continual_training_ready_step_share and
    # continual_training_hold_step_share) and say what a failing plan calls
    # for instead: find what the failed draws have in common, run an
    # experiment on it, update the model. A rehearsal from a training
    # level's start that some draws fail ends with the same reminder
    # (training_check.learn_reminder). Both shares still apply, and the
    # agent hears of the hold's end once it is reached. Four of the six
    # saved EMPIRIC runs that reached a share had waited for it: round es3's
    # Bridge seed 0 won training at step 949, had no plan that passed, and
    # sent 71 Waits of 120 steps to open the test level.
    continual_training_learn_prompt = False
    # Whether the plan that passes such a rehearsal must also win in the real
    # level, from its start, before the next level opens. The agent calls
    # play_passed_plan, which resets the level and plays the plan as it was
    # rehearsed. A plan whose lines already won an episode from its first step
    # is not played again. When the plan does not win, its recording is kept
    # and no plan counts until the model or its fit changes. The share of the
    # steps above still ends the hold. Needs
    # continual_training_whole_plan_check. Round es3's Fan seed 2 won training
    # by correcting as it went, then left with a plan that won 15 of 16 draws
    # of its model and none of 16 with the real physics.
    continual_training_play_passed_plan = False
    # Whether the agent also writes the conditions for winning and losing as
    # predicates (goal_conditions.py), and the last won training level is held
    # until its recordings show each of them both true and false, or the agent
    # says why one cannot be tested. The hold ends at the same share of the
    # run's steps. Without it, a model can hold a rule for something that
    # never happened, and no rehearsal shows that the rule is a guess.
    # Needs continual_training_whole_plan_check, and takes the place of
    # continual_unmoved_readings_note.
    continual_goal_conditions_check = False
    # Whether the predictive check also compares each real plan line that a
    # rehearsal covers with the plain range of that rehearsal's draws
    # (agent_sdk/prediction_range.py), on the features the model scores and
    # on the position (continual_prediction_position_features) of the
    # goal's objects. The agent writes nothing for it and sets no limit. It
    # sees each miss: OUTSIDE when the reading is more than
    # continual_prediction_range_floor beyond every draw, WIDE when the
    # draws cover more than continual_prediction_wide_share of the real
    # motion. Information only. continual_predictive_check scores in units
    # of a spread that holds the fit's own error width, so a model that fits
    # badly or draws widely is never surprised: on round es9's Fan seeds 1
    # and 2 it scored 26 requests and found no miss of the ball, worst 1.6
    # spreads against a limit of 3.4. In 17 saved Fan runs the stop distance
    # of the training rolls was outside or wide in at most 1 roll of each of
    # the 3 won runs, and in at least 6 of 10 rolls of each of the 14 lost
    # runs. Needs continual_predictive_check, which installs the scored
    # features.
    continual_prediction_range_check = False
    # How far beyond the draws a real reading may lie: this floor, or
    # continual_prediction_range_sigmas times the feature's observation
    # noise where that is more. The reading carries the noise and the draws
    # carry none: with the floor alone, an object at rest under a perfect
    # model read OUTSIDE in 1.4% of readings at 2 mm of noise, 32% at 5 mm
    # and 62% at 10 mm. A quantity that stays within the tolerance for real
    # and in every draw gets no check.
    continual_prediction_range_floor = 0.005
    continual_prediction_range_sigmas = 3.0
    continual_prediction_wide_share = 0.3
    # Whether the last won training level is also held until the newest
    # continual_prediction_bar_motions checks that count have at most
    # continual_prediction_bar_misses not predicted. A check counts for a
    # position (continual_prediction_position_features) of an object in the
    # goal that moved at least continual_prediction_min_motion in the real
    # line, and repeats of one motion count once, so neither a quantity
    # that stays still nor one easy motion run many times meets the bar.
    # The hold ends at the same
    # share of the run's steps as the others. Needs
    # continual_prediction_range_check and continual_training_whole_plan_check.
    # On the saved Fan runs, 5 motions with 1 miss allowed pass the 3 won
    # runs and none of the 14 lost ones.
    continual_prediction_training_bar = False
    continual_prediction_bar_motions = 5
    continual_prediction_bar_misses = 1
    continual_prediction_min_motion = 0.05
    continual_prediction_position_features = ["x", "y", "z"]
    # Whether such a rehearsal also names the parameters that the recordings
    # have hardly narrowed and that change what the plan does, so that the
    # agent knows what to measure next.
    continual_training_experiment_hint = False
    # Whether the prompt of an arm that writes predicates says to end a Wait on
    # what it waits for, with the count as an upper limit only. Round es4's
    # Fan plans timed every Wait with the agent's own model, so an error in
    # that model moved each press. Prompt text only: the Wait skill and its
    # stopping rules stay as they are.
    continual_wait_condition_prompt = False
    # Whether a Wait whose own condition (its ``-> {...}``) never came ends the
    # plan there, before the lines left in it, in a rehearsal as for real. The
    # Wait's own verdict decides: one that ended on its condition goes on to
    # the next line. Off, the real plan stops through the divergence check and
    # the rehearsal goes on, so it scores lines the real plan never runs.
    continual_unmet_wait_stops = False
    # Whether a real plan stops, with lines left, after the first line whose
    # outcome contradicts every draw of the plan's rehearsal on a yes-or-no
    # fact (agent_sdk/first_surprise.py). The real fact is read from the
    # observations, on predicates that read no model memory. Off, only the
    # outcomes the plan's lines name are compared.
    continual_stop_at_surprise = False
    # Whether a Wait reads its condition as during-conditions are read: on the
    # frame the agent would act on (the noisy views, the belief over them and
    # the inferred memory), and only once it has held on two steps in a row.
    # Each joint draw of a rehearsal reads it the same way. Off, a Wait reads
    # the exact state, which no observation shows.
    continual_wait_reads_observation = False
    # Whether sim.run rehearses a plan function (agent_sdk/plan_function.py):
    # a Python generator that yields plan lines and reads predicates between
    # them, run once per draw, so a rehearsal can score a plan whose rest
    # depends on where a step lands. A real request stays plan text; the
    # rehearsal covers a request of the lines all draws share. Round es1's
    # Fan seed 2 could not pass the test gate: its first stage left the ball
    # within its window in 10 of 16 draws, and no fixed rest won in 12.
    continual_plan_function = False
    # The most lines a plan function may yield
    # in one rollout of a rehearsal, so a loop cannot run away.
    continual_plan_function_max_lines = 80
    # How many other draws of the observation noise a rehearsal from the
    # current observation replays the model's memory update on, over the
    # current episode's frames; 0 for none. A rehearsal's notes then name
    # each memory entry that ends different, in its discrete part, in a
    # re-draw: the rule that writes it turns on the noise. In round bal2's
    # Balance seed 1 the model took the nearest block as a weld's partner,
    # two blocks were 1.3 mm apart in distance under 5 mm of noise, and
    # the memory held half of the beam.
    continual_memory_noise_redraws = 0
    # Whether a joint rehearsal's report also scores its rollout from the
    # belief mean, at the fit's point estimate (the values the planning
    # model runs at), with the task's evaluator as it scores a draw, and
    # says so when that rollout ends the episode in GAME_OVER, or solves
    # it, and no scored draw does. A point estimate at the edge of the
    # belief (a value at its bound, a fit cut short) can then predict a
    # loss that every draw misses.
    continual_rehearsal_mean_verdict = False
    # Whether the rehearsal gate on a test level also refuses, once and
    # charging nothing, a request whose rehearsal's report ended with notes
    # that no run_python output showed in full, and shows them in the
    # refusal, so the request sent again runs. Agents often print only a
    # report's first line or the fields they parse (round 27's Fan seed 0
    # and Domino seed 0 both lost on a step whose rehearsal warned, in a
    # note their code never printed).
    continual_rehearsal_notes_gate = False
    # Whether a rehearsal-gated arm's prompt tells the agent to act, on a
    # test level, on the plan whose rehearsal from the current observation
    # has the highest P-hat, with cost (pieces, steps, reward terms) only
    # breaking ties. Round 29's Domino seed 1 pushed at P-hat 0.81 over a
    # plan near 0.93 with one more blue, to save a blue.
    continual_rehearsal_win_first = False
    # Whether a skill request on a training level that has been reset and
    # not won waits as one on a test level does: for a loaded (and, where
    # the arm asks, fitted) model and for a rehearsal on the joint belief
    # from the current observation. Raw control waits for the model. The
    # first attempt stays free, since a model needs a recording; no P-hat
    # is asked for, so an experiment passes once rehearsed. Round 32's
    # Bridge seed 2 reset nine times, spent its 20,000 steps on one level
    # and never wrote a model. Needs continual_require_model_on_test and
    # continual_rehearsal_gate.
    continual_practise_after_reset = False
    # Whether skill requests wait, at set points, for a record of the
    # belief the next step leans on (predicators/agent_sdk/tools/
    # claim_check.py): at each reset of a training level from
    # continual_claim_check_resets on, once a training level when a
    # rehearsal reaches continual_claim_check_win_p_hat, and once a test
    # level when the agent acts below continual_claim_check_low_p_hat.
    continual_claim_check = False
    continual_claim_check_resets = 2
    continual_claim_check_win_p_hat = 0.5
    continual_claim_check_low_p_hat = 0.75
    # Whether an episode that ends (win or game over) while bodies are
    # still moving keeps recording until they come to rest, up to
    # ``continual_record_until_rest_max_steps`` actions, with the robot
    # holding its last command. The frames are not level steps and do not
    # change the verdict; they join the recording the fit reads. Round
    # 30's Domino seed 3 recording ended at the win with its turning
    # domino mid-fall, so no fit could see where it landed.
    continual_record_until_rest = False
    continual_record_until_rest_max_steps = 120
    # Whether a joint rehearsal's report names the scored features its
    # rollout from the belief mean drives past the range the recordings
    # show, by more than twice their declared observation noise: no
    # recording tests the model there, so its error there can exceed the
    # draws' spread (a lift law used above any recorded height). Needs
    # continual_predictive_check, which installs the scored features.
    continual_rehearsal_support_note = False
    # Whether a joint rehearsal's report names the scored bodies its rollout
    # from the belief mean moves faster than any recording shows them moving
    # under the same switch pattern. Round fixes_r33's Fan seed 3 braked its
    # ball at about 0.14 m/s with one fan on, where the recordings with that
    # fan alone stayed near 0.06 m/s, and every position stayed inside the
    # recorded range until the ball left the deck. Needs
    # continual_predictive_check, which installs the scored features.
    continual_rehearsal_speed_note = False
    # Whether the message that opens a level without resets names the
    # readings that stood at zero in every recording so far: no recording
    # shows what changes them, so the model's rule for them is untested.
    continual_unmoved_readings_note = False
    # Whether a fit report compares how far each scored body goes in the
    # segments the fit kept with the replays at the fitted values, and
    # names the features whose replays stop short of a recorded highest or
    # lowest value by more than the noise allows; a rehearsal of the fitted
    # model repeats it. A fit trades reach for a closer match elsewhere
    # (round fixes_r18's Balloons seed 0 raised a drag that quieted its
    # balloons' sideways swing and stopped its box 0.04 to 0.07 m short of
    # four recorded peaks), and a failure that turns on how far a body goes
    # can then happen while a rehearsal clears it.
    continual_fit_reach_check = False
    # Whether that check's findings on on/off changes (an exact reading
    # that a recording takes from 0 to 1 or back) lead the fit report, each
    # with its object, its recording, its step and the steps its replay
    # covered, instead of closing the list of gaps. Such a gap
    # is an event the model misses, not a distance it falls short by. Needs
    # continual_fit_reach_check.
    continual_fit_onoff_note = False
    # Whether a fit report with a joint belief names the parameters whose
    # most likely value sits on an end of the range the model declares, and
    # a rehearsal of that model repeats it. The recordings push such a
    # parameter past that end, and no draw of the belief goes beyond it
    # (round fixes_r22's Balloons seed 1 fitted its balloon mass at 0.03,
    # the top of its declared range, and its report did not say so).
    continual_fit_bound_note = False
    # Whether a from-assets fit's belief traces a line for each engine
    # material the model does not declare, through the model's own value
    # of it, so the joint draws of that material follow the recordings.
    # Off, each is drawn from its plausible range alone, which can
    # contradict what the recordings show (a ball drawn with a rolling
    # friction that would have stopped it in every recording).
    belief_material_lines = False
    # Whether a from-assets model's engine materials that the model does
    # not declare keep the scene's own values in every joint draw: the
    # belief covers the declared parameters only, and the agent declares
    # each material a plan can turn on. Takes precedence over
    # belief_material_lines. Off, each undeclared material is drawn from
    # its plausible range, and a draw far from the scene's value can
    # change what the model does altogether (round fixes_r37's Fan seed 2
    # drew a rolling friction of the ball that froze it in all 16 draws
    # of a rehearsal, so the rehearsal could not see the ball run off the
    # table).
    belief_keep_undeclared_materials = False
    # Whether the values cut from a parameter's declared range since an
    # earlier version of simulator.py stay in the rehearsal while the
    # recordings allow them. Each fit tries the cut values and reports
    # them; a rehearsal adds up to half as many draws again at the ones
    # the recordings do not exclude. The added draws do not count in
    # P-hat, and a lost one counts as a lost draw for
    # continual_rehearsal_safe_plan. Off, a range the agent narrows takes
    # the worlds outside it out of the rehearsal, whatever the reason:
    # round es1's Balloons seed 1 moved a burst height's range from
    # [0.95, 1.30] to [1.25, 1.45] with no burst recorded, its lost draws
    # went to 0, and the real balloon burst below it.
    belief_keep_cut_ranges = False
    # Whether a from-assets scene model gives each body it built as one box
    # or sphere the size its object's observation gives (x_len, y_len and
    # z_len, half_x, half_y and half_z, or radius), rebuilding the body when
    # a state sets another size. Off, a body keeps the size it was built
    # with, so a model built for one level's sizes cannot replay another
    # level's recordings, and the fit drops them.
    scene_observed_sizes = False
    # Whether the harness loads the scene of a from-assets model: every
    # body of each level's scene manifest, built as the deployment builds
    # it, with the scene of the level a state belongs to swapped in when
    # the state is set. The model then adds only what a manifest leaves
    # out: masses, contact materials, the features no body pose carries
    # and the mechanisms. Off, the model's own initialize_pybullet builds
    # every body. Direct + base simulator
    # (agent_continual_direct_base_sim) needs it on: the simulator the
    # harness supplies is this loaded scene with no model on it.
    scene_manifest_loader = False
    # Under scene_manifest_loader, whether an object with a static base
    # stands, in every state, at the pose its level's own scene has it at
    # (the level's clean initial state, the source of the manifest's sizes
    # and of the poses of the bodies no observation names), unless a state
    # shows it moved by more than the declared observation noise explains.
    # Off, each state's own noisy reading places it.
    scene_loader_static_poses = True
    # Whether a fit's parameter belief sets its temperature per recorded
    # segment: each segment's error above its declared noise counts as one
    # error that persists through that segment, and separate segments'
    # evidence adds up. Off, the whole fit's error above the noise counts
    # as one error, so the temperature grows with the number of recordings.
    belief_segment_temperature = False
    # Whether a model arm checks each skill request that ran in full
    # against the joint-draw rehearsal from the live observation that
    # began with it: when the outcome lies outside the draws (beyond what
    # chance allows over the model's scored features), the result says so
    # and the fitted program's parameter belief runs from then on at no
    # less than the temperature that would have put the outcome two
    # predictive spreads out (an edit of the program starts over). A fit
    # measures error on the recordings it was fitted on; this measures it
    # on steps it had not seen.
    continual_predictive_check = False
    # Active wall-clock cap per env run, in hours (6.5). 0 or None sets no
    # limit, and then nothing an agent reads speaks of time; the run's
    # active time is still recorded.
    continual_wall_clock_hours: Optional[float] = 0.0
    # One directory per run (predicators/run/paths.py):
    # <continual_runs_dir>/<approach>/<experiment_id>/seed<k>/run_<stamp>/
    # holds the scorecard, the level recordings, the agent's files and
    # the video, beside the launch's logs (the same subdir --log_file
    # names, so keep this equal to the log root).
    continual_runs_dir = "logs"
    # Save a PNG render at level start, after each skill invocation, on
    # resets and at episode ends (4.7).
    continual_render = True
    # Primitive-only arms flush the recording every N steps; skill arms
    # flush at every invocation regardless.
    continual_flush_every_steps = 50
    # Write recordings/<run_id>/run.mp4 when the run ends: the recorded
    # actions replayed through the env with a label panel (level, goal,
    # the skill running, steps against the cap, resets) beside the
    # render. One frame every continual_video_stride steps at video_fps;
    # a 900 px PyBullet render costs about 1 s on a CPU node, so stride 2
    # keeps a 5000-step run's video under an hour. The offline builder
    # scripts/continual_video.py takes the same flags.
    continual_make_video = False
    continual_video_stride = 2
    # The oracle controller gives up a level after this many planning or
    # execution failures (6.7).
    continual_max_replans_per_level = 20
    # An agent that plays this many consecutive rounds of its
    # conversation without an env step or model work has stalled; the
    # run ends (6.5). A round is one harness message and the agent's
    # turn on it. There is no per-round clock: the run's wall-clock cap
    # is the only clock.
    continual_max_idle_rounds = 5
    # Observation-noise channel (docs/uncertainty/design.md, 3.1):
    # additive zero-mean Gaussian noise on every non-robot object's
    # position features (x, y, z; metres) and orientation features (rot,
    # roll, pitch, yaw and a Type's angular_features; radians) in the
    # frame the agent sees and in the data it reads. Discrete features
    # and the robot's own state stay exact, one draw per env step keyed
    # by (seed, level, episode, step), and everything the harness judges
    # (evaluators, checkpoints, the level index) keeps the true state.
    # 0 disables a class; both 0 is the exact-observation protocol.
    continual_obs_noise_position = 0.0
    continual_obs_noise_orientation = 0.0
    # The scalar-reading class (section 3.1, build-order step 7):
    # additive, unclipped Gaussian noise on bubbling_level, water_volume,
    # spilled_level and any feature a Type declares in sensor_features,
    # in the reading's own units; switch states stay exact. Boil's sweep
    # points sit against its ramp step of 0.15 and its 0.07 boil margin,
    # about 0.03, 0.07 and 0.15, swept as an axis separate from pose
    # noise.
    continual_obs_noise_scalar = 0.0
    # Names of features that are observed without noise although their class
    # has some. A level that is lost when a reading leaves zero needs that
    # reading here: with noise, half of its readings are above zero, and a
    # rehearsal from the current observation then starts as lost.
    continual_obs_exact_features: List[str] = []
    # Whether the channel is declared: the agent's contract states the
    # sigmas and the model arm's fit folds them into its likelihood
    # (predicators/observation_noise.py). Off is the harder ablation
    # where the agent has to find the noise itself and the harness's
    # model tools know nothing about it either.
    continual_obs_noise_declared = True
    # The first observation of every episode (a level's start, and again
    # after each reset) is exact in every feature it shows; the later ones
    # carry the noise, and what no observation shows stays hidden. The
    # state belief keeps an object at that exact pose until something may
    # have moved it, and a noisy reading that is no pose, such as a level,
    # until the next observation (predicators/start_poses.py). For the
    # state-based setting: a camera's first image is no exact pose.
    continual_exact_first_observation = False
    # RGB-D and segmentation observations (docs/protocol/rgbd.md,
    # predicators/rgbd). The agent's state gives each object one feature,
    # its id in the mask images, and calibrated cameras give the rest as
    # colour, depth and mask images. The robot's own state stays. The
    # masks are the simulator's. The feature noise above does not apply;
    # the depth images have their own. Skills and evaluators keep the true
    # state. Supports the Direct arm, and EMPIRIC with
    # continual_rgbd_perception.
    continual_rgbd_observation = False
    # For an arm with a model: its own code, ./perception.py, turns each
    # frame into object poses, and the fit, the belief and the rehearsals
    # work on those. Needs a frame of every step. The two sigmas are the
    # errors of those poses (metres, radians) that the fit and the belief
    # assume.
    continual_rgbd_perception = False
    continual_rgbd_pose_sigma = 0.002
    continual_rgbd_angle_sigma = 0.02
    # The function in ./perception.py also gets the episode so far: every
    # earlier frame, the robot's readings, the actions and its own results.
    # The states then mark an object as unseen (``is_seen`` 0) while its mask
    # covers fewer than unseen_pixels pixels over all cameras and less than a
    # tenth of the most it covered before in the episode, and the fit leaves
    # its values out. A file that reads the actions is run a second time
    # without them, and the agent is told where an object in view differs.
    continual_rgbd_history = False
    continual_rgbd_unseen_pixels = 30
    # Fixed parts of the world, such as "table", that the agent's object list
    # names beside the objects, with a mask id as theirs. Only the agent's
    # view has them: the skills, the goal and the win rule know nothing of
    # them. An arm that tracks objects gives each a pose, and the one of an
    # episode's first frame stands for the whole episode, without noise.
    continual_rgbd_fixed_objects: List[str] = []
    # The states of an arm that tracks objects also give each object the mean
    # colour of its pixels (mean_red, mean_green, mean_blue, 0 to 1). It is
    # measured on an episode's first frame and stands for the whole episode.
    continual_rgbd_mean_colour = False
    # A mark that a level puts on an object, such as the patch of wet glue
    # on a bridge block, carries that object's mask id. When off, the mark's
    # pixels carry the id of no object, so code that reads an object through
    # its mask sees a hole where the mark is and never the mark's colour. The
    # mark gets no id of its own: the agent must find its colour itself.
    continual_rgbd_marks_in_masks = False
    # Tell an arm that observes through cameras that masks and depth do not
    # show how an object looks, and to compare the colour images from before
    # and after a step that tests an idea. Text only, and it names no domain.
    continual_rgbd_compare_colour_images = False
    # Tell an arm that observes through cameras that a new level has other
    # objects in other places, and to tie each value of its model to something
    # it can see of an object. Text only, and it names no domain.
    continual_rgbd_values_from_sight = False
    # After an arm that models the scene loads a new version of its scene,
    # draw it from the real cameras and tell it where the depths differ from
    # the frame that opened the episode (predicators/rgbd/scene_check.py).
    # Information only: nothing is refused for it. Needs
    # continual_rgbd_perception.
    continual_rgbd_scene_check = False
    continual_rgbd_num_cameras = 3
    continual_rgbd_width = 640
    continual_rgbd_height = 480
    # The fixed cameras stand evenly around the scene, this far (metres)
    # from its centre, and look down at it.
    continual_rgbd_camera_distance = 1.2
    continual_rgbd_camera_fov = 45.0
    continual_rgbd_camera_pitch = -35.0
    # One more camera that moves with the hand. Its pose is in each frame.
    continual_rgbd_wrist_camera = True
    continual_rgbd_wrist_camera_fov = 58.0
    # A frame is stored every this many steps, and whenever a skill ends.
    continual_rgbd_frame_stride = 5
    # Depth noise in metres at one metre; it grows with the square of the
    # distance, as a stereo camera's does. Pixels at a depth jump of at
    # least edge_jump metres lose their reading with chance edge_dropout.
    continual_rgbd_depth_noise = 0.0027
    continual_rgbd_edge_dropout = 0.5
    continual_rgbd_edge_jump = 0.02
    # The execution-time belief (docs/uncertainty/design.md, sections
    # 3.3 and 3.6; predicators/observation_belief.py). Under a declared
    # channel the observation carries, beside the raw frame, the
    # smoothed frame: per object, the mean of its noisy features over
    # the frames it has rested through (up to continual_belief_window,
    # rest judged at continual_belief_sigmas standard errors, like the
    # fit-side filter), with the spread sigma / sqrt(frames). The atoms
    # the agent is unsure about are listed with the fraction of
    # continual_belief_draws draws of the belief on which they hold; an
    # invocation's expected outcome is checked by the same fraction (an
    # atom is missing when it holds on fewer than half the draws), so one
    # noisy frame never aborts a healthy plan; and sim.run(plan,
    # belief_draws=K) rolls a plan from K draws of the belief, which
    # certifies a placement over where its target may really be. Off,
    # or an exact channel: the raw frame, the hard atom check and no
    # belief draws.
    # Keep point-state smoothing when explicit uncertainty decisions are off.
    continual_uncertainty_decisions = True
    continual_belief_frame = False
    # A resting object's estimate averages at most this many frames, so
    # its spread never falls below sigma / sqrt(window).
    continual_belief_window = 8
    continual_belief_sigmas = 3.0
    continual_belief_draws = 16
    # The joint belief (docs/uncertainty/principled-belief.md; paper
    # Section 3.2 and Appendix B.3): the parameter factor is a generalized
    # posterior of the rollout fit's own loss, with its temperature
    # estimated from the misfit, approximated by independent posteriors
    # along lines through the MAP (code_sim_learning/parameter_belief.py).
    # Rehearsal estimates and monitoring average over belief_joint_draws
    # joint draws: a parameter draw, a state draw from the execution-time
    # belief, the program memory that parameter draw implies, and a
    # planner seed. 0 keeps the legacy uncertainty path (interval widths,
    # margin sweeps, ensembles).
    belief_joint_draws = 0
    # A line is traced outward until its negative log posterior rises by
    # this much (12.5 = five standard deviations of a Gaussian), with at
    # most belief_line_max_evals objective passes per parameter.
    belief_line_cutoff = 12.5
    belief_line_max_evals = 24
    # sim.refine scores up to this many proposals on the common joint
    # draws and returns the best with its estimate on fresh draws.
    belief_refine_candidates = 8
    # Experiment scoring: sensor-noise samples of each joint draw's final
    # observation (the rollouts themselves use the K joint draws).
    belief_info_noise_samples = 64
    # The frames a rehearsal's episode prefix is scored on: the observed
    # frames ("observed", paper Appendix B.4) or the state factor's mean
    # at each step ("smoothed"), which keeps observation noise from
    # reading as motion in trajectory rules such as Domino's cascade.
    belief_prefix_frames = "observed"
    # The state factor's constant per-step probability that an object
    # starts to move (Bayesian online change-point detection over the
    # last continual_belief_window frames).
    continual_belief_motion_hazard = 0.02
    # Motion in the state factor (observation_belief.with_motion). The
    # frames record positions only; the true state's body velocities ride
    # in its simulator state, and the sanitized view kept them, so a draw
    # carried the exact velocity under a noisy channel, while the
    # quasi-static settle of a draw zeroed it. On, the noisy view drops
    # the velocities, a body the belief sees moving gets its velocity
    # estimated from the frames (the frame carries the mean, each draw a
    # draw around it), and a draw's settle keeps the velocity the draw
    # records. Off keeps the legacy handling. EMPIRIC from assets only.
    continual_belief_velocities = False
    # Stage each body's recorded velocity again after a state restore's
    # domain hook, which can clear it by repositioning the body. Off
    # keeps the velocity the hook leaves. EMPIRIC from assets only.
    continual_restage_velocities = False
    # The frames a moving body's velocity line is fitted over (all of
    # them, else their latest half; observation_belief.with_motion). A
    # count of its own, so the longer continual_belief_window a resting
    # body's position needs does not stretch the line over a motion that
    # started a few frames ago.
    continual_belief_velocity_frames = 16
    # Whether each axis of a body that moves gets its speed from all of those
    # frames, by a line or, where its readings bend, by a parabola's slope at
    # the end (observation_belief._speed_now). Off, all axes share one line,
    # over the latest half of the frames once any axis changes speed, so a
    # steady axis loses half its readings and a changing one lags. Which
    # bodies move is judged the same way.
    continual_belief_velocity_per_axis = False
    # A reached level's initial state as the agent's list of levels gives
    # it (ProtocolSession.observed_tasks). Off: episode zero's first noisy
    # frame. On, with the belief: the pooled belief over the opening frames
    # of every episode of the level, all of which start from that one state
    # (observation_belief.initial_frame_belief).
    continual_pooled_level_init = False
    # Slack (in reward units) below a task's ``early_stop_min_reward`` bar
    # that still counts as solved for early stopping. Only tasks that set
    # ``EnvironmentTask.early_stop_min_reward`` are affected (e.g. domino
    # min-block tasks set it to the optimal reward, 1 - block_cost * K*):
    # with the default 0.0, training continues until the agent solves at
    # the bar (or cycles run out) instead of stopping on an inefficient
    # solve. Tasks that leave the bar None keep the plain solved criterion.
    online_learning_early_stopping_reward_slack = 0.0
    # When True, ignore ``EnvironmentTask.early_stop_min_reward`` entirely:
    # any solved (env-accepted) training episode counts toward early
    # stopping, regardless of its reward. Episode legitimacy is still
    # enforced by the env's solved verdict itself; only the optimality
    # requirement is dropped. Subsumes any reward_slack setting.
    online_learning_early_stopping_ignore_reward_bar = False
    # When True, the early-stopping cycle does NOT re-run testing, provided
    # every cycle is already being tested (skip_test_until_last_ite_or_early
    # _stopping is False). On the early-stopping cycle learning is skipped, so
    # the model is identical to the one the previous cycle already tested;
    # re-testing it only re-measures test-time stochasticity at full test-set
    # cost. Has no effect when skip_test_until_last_ite_or_early_stopping is
    # True, since then the early-stopping cycle is the model's only test.
    online_learning_early_stopping_skip_redundant_test = False
    # Maximum number of training tasks to give a demonstration for, if the
    # offline_data_method is demo-based.
    max_initial_demos = float("inf")
    # If this is False, then environment interactions can only take place
    # on tasks that have no demonstrations.
    allow_interaction_in_demo_tasks = True
    # Maximum number of steps to run an InteractionRequest policy.
    max_num_steps_interaction_request = 100
    # Whether to pretty print predicates and NSRTs when NSRTs are loaded.
    pretty_print_when_loading = False
    # Used for random seeding in test environment.
    test_env_seed_offset = 10000
    # Run each test episode in a freshly-constructed env instance (the
    # generated test tasks are shared, so the tasks are identical).
    # State-level resets on a long-lived PyBullet env leave
    # history-dependent residuals - velocities the reconstruction diff
    # skips, auxiliary joints no reset touches, contact-solver state
    # that survives ``restoreState`` - so by test time the world's
    # behavior depends on everything the run executed before it
    # (measured on run_20260721_205821 seed0: the captured plan's
    # cascade stalled mid-chain in the run's long-lived env but
    # completes deterministically, 10/10 across placement jitters, in a
    # fresh env). Same rationale as the fresh-env-per-rollout sysID fix
    # in code_sim_learning.rollout_env. Envs that cannot be duplicated
    # (GUI mode: one client only) fall back to the shared instance; see
    # ``BaseEnv.make_fresh_test_instance``.
    test_fresh_env_per_episode = True
    # Optionally define test tasks in JSON format
    test_task_json_dir = None
    # The method to use for segmentation. By default, segment using options.
    # If you are learning options, you should change this via the command line.
    segmenter = "option_changes"
    # The method to use for generating demonstrations: "oracle" or "human".
    demonstrator = "oracle"
    # DPI for rendering the state. Increase this if video quality is poor.
    # Note that for unit testing, we use a much smaller value by default,
    # which is set in utils.reset_config(). If you want higher-quality videos
    # in unit tests, make sure to pass in a value for `render_state_dpi` into
    # your call to utils.reset_config().
    render_state_dpi = 150
    approach_wrapper = None
    # Normally, excluding goal predicates does not make sense, because then
    # there is no goal for the agent to plan towards. This is intended to be
    # used by VLM predicate invention, where we want to invent goal predicates
    # and different task goals are provided to the agent and the demonstrator.
    allow_exclude_goal_predicates = False
    # Normally, State.allclose() raises an error if the simulator state of
    # either of its arguments is not None.
    allow_state_allclose_comparison_despite_simulator_state = False

    env_include_bbox_features = False

    # Cross-cutting partial-observability flag. When True, envs that
    # support it hide selected latent features in `get_observation()`
    # (e.g. pybullet_boil hides `heat_level` and exposes a derived
    # `bubbling_level` instead), the GT simulator factories dispatch to
    # their `gt_simulator_po` variants, and the sim-learning approaches
    # switch their synthesis prompt to the recurrent 5-arg rule form.
    # Each env decides which of its features count as latent.
    partially_observable = False
    # cover_multistep_options env parameters
    cover_multistep_action_limits = [-np.inf, np.inf]
    cover_multistep_degenerate_oracle_samplers = False
    cover_multistep_max_tb_placements = 100  # max placements of targets/blocks
    cover_multistep_max_hr_placements = 100  # max placements of hand regions
    cover_multistep_thr_percent = 0.4  # target hand region percent of width
    cover_multistep_bhr_percent = 0.4  # block hand region percent of width
    cover_multistep_bimodal_goal = False
    cover_multistep_goal_conditioned_sampling = False  # assumes one goal
    cover_blocks_change_color_when_cover = False

    # bumpy cover env parameters
    bumpy_cover_num_bumps = 2
    bumpy_cover_spaces_per_bump = 1
    bumpy_cover_right_targets = False
    bumpy_cover_bumpy_region_start = 0.8
    bumpy_cover_init_bumpy_prob = 0.25

    # regional bumpy cover env parameters
    regional_bumpy_cover_include_impossible_nsrt = False

    # blocks env parameters
    blocks_num_blocks_train = [3, 4]
    blocks_num_blocks_test = [5, 6]
    blocks_holding_goals = False
    blocks_block_size = 0.045  # use 0.0505 for real with panda
    blocks_high_towers_are_unstable = False

    # balance env parameters
    balance_num_blocks_train = [2, 4]
    balance_num_blocks_test = [4, 6]
    # balance_num_blocks_test = [2]
    balance_holding_goals = False
    balance_block_size = 0.045  # use 0.0505 for real with panda
    balance_wierd_balance = False

    # grow env parameters
    # Use skill-factory-based option implementations
    grow_use_skill_factories = True
    grow_plant_same_color_as_cup = False
    grow_weak_pour_terminate_condition = False
    grow_place_option_no_sampler = False
    grow_num_cups_train = [2]
    grow_num_cups_test = [2, 3]
    grow_num_jugs_train = [2]
    grow_num_jugs_test = [2]

    # laser env parameters
    laser_zero_reflection_angle = False
    laser_use_debug_line_for_beams = False

    # ants env params
    ants_ants_attracted_to_points = False

    # playroom env parameters
    playroom_num_blocks_train = [3]
    playroom_num_blocks_test = [3]

    # cluttered table env parameters
    cluttered_table_num_cans_train = 5
    cluttered_table_num_cans_test = 10
    cluttered_table_can_radius = 0.01
    cluttered_table_collision_angle_thresh = np.pi / 4
    cluttered_table_place_goal_conditioned_sampling = True

    # repeated nextto env parameters
    repeated_nextto_num_dots = 15
    repeated_nextto_nextto_thresh = 0.5

    # painting env parameters
    painting_initial_holding_prob = 0.5
    painting_lid_open_prob = 0.3
    painting_num_objs_train = [2, 3]
    painting_num_objs_test = [3, 4]
    painting_max_objs_in_goal = float("inf")
    painting_goal_receptacles = "box_and_shelf"  # box_and_shelf, box, shelf
    painting_raise_environment_failure = True

    # repeated_nextto_painting (rnt_painting) env parameters
    rnt_painting_num_objs_train = [8, 9, 10]
    rnt_painting_num_objs_test = [11, 12, 13]
    rnt_painting_max_objs_in_goal = 2

    # tools env parameters
    tools_num_items_train = [2]
    tools_num_items_test = [2, 3]
    tools_num_contraptions_train = [2]
    tools_num_contraptions_test = [3]

    # sandwich env parameters
    sandwich_ingredients_train = {
        "bread": [2],
        "patty": [1],
        "ham": [1],
        "egg": [1],
        "cheese": [1],
        "lettuce": [1],
        "tomato": [1],
        "green_pepper": [1],
    }
    sandwich_ingredients_test = {
        "bread": [2],
        "patty": [1],
        "ham": [1],
        "egg": [1],
        "cheese": [1],
        "lettuce": [1],
        "tomato": [1],
        "green_pepper": [1],
    }

    # general pybullet parameters
    pybullet_draw_debug = False  # useful for annotating in the GUI
    pybullet_camera_width = 335  # for high quality, use 1674
    pybullet_camera_height = 180  # for high quality, use 900
    pybullet_sim_steps_per_action = 20
    # Whether each state of a PyBullet env carries the reading of a force
    # and torque sensor at the robot's hand joint, as
    # simulator_state["wrist_wrench"]: the force (N) and torque (N m) the
    # arm applied to the hand, in the world frame, averaged over the
    # physics steps of the action that led to the state, and zero for a
    # state no action led to. The reading carries no observation noise.
    # A model of the scene computes it with the same function, so a
    # predicate that reads it holds a meaning in a rehearsal too.
    pybullet_wrist_wrench = False
    pybullet_max_ik_iters = 100
    pybullet_ik_tol = 1e-3
    pybullet_robot = "fetch"
    # Override the sim gripper's closed-finger joint value (metres). None keeps
    # each robot's built-in default (Panda: 0.03). Lower it to clamp a thin
    # object the default gap is wider than (e.g. the real 0.029 m domino).
    pybullet_closed_fingers = None
    # How many more planner seeds a skill tries when motion planning finds no
    # path though neither the start nor the goal is in contact. In a model
    # and in the real run alike; a request that failed on its path would
    # otherwise need a new rehearsal before it could try again.
    skill_motion_plan_extra_seeds = 0
    pybullet_birrt_num_attempts = 10
    pybullet_birrt_num_iters = 100
    pybullet_birrt_smooth_amt = 50
    pybullet_birrt_extend_num_interp = 10
    pybullet_birrt_path_subsample_ratio = 1
    pybullet_birrt_contact_margin = -0.001
    # During a lift after grasping, the held object can start in shallow
    # penetration from grasp settling. Allow escaping these initial contacts
    # only up to this depth; deeper penetration remains a collision. 6mm
    # covers a tall block grasped mid-rock (a ~7 degree tilt frozen into the
    # grasp puts a 10cm block's corner ~4-5mm below its resting plane).
    pybullet_birrt_shallow_held_contact_margin = -0.006
    # Required separation (metres) from "bystander" bodies during BiRRT -
    # bodies the plan neither starts nor deliberately ends in proximity of.
    # The hard contact margin above tolerates ~1mm of penetration (needed
    # for resting contacts), which lets a planned path physically graze a
    # bystander; against knife-edge objects (dominoes) that graze topples
    # them and voids the episode (run_20260712_122549 test task1). Bodies
    # already within this clearance of the robot/held object at the start
    # or goal configuration are treated as intended contact partners and
    # keep the hard margin. 0 disables the clearance entirely.
    pybullet_birrt_bystander_clearance = 0.003
    # The planned path is checked again with samples at most this far apart
    # (radians, largest joint move). The search itself samples more
    # coarsely, by pybullet_birrt_extend_num_interp, and a path can pass
    # through a body between two of its samples. A path that fails is
    # planned once more with this spacing. 0 skips the check. The Boil
    # configs set 0.01.
    pybullet_birrt_path_check_step = 0.0
    # The most collision checks that second plan may use before the move
    # is refused.
    pybullet_birrt_replan_max_checks = 50000
    # Required separation (metres) between the HELD OBJECT and bystander
    # bodies during BiRRT. The held object hangs on a grasp constraint and
    # lags the end effector's mid-path orientation swings by ~0.05 rad
    # (~7 mm at the tip of a 15 cm domino), so a plan that clears a
    # bystander by only pybullet_birrt_bystander_clearance still
    # physically grazes it at execution (run_20260717_230436 test task1:
    # a transported domino toppled a standing one the plan cleared by
    # 3 mm). Bodies already within this clearance of the held object at
    # the start or goal configuration fall back to the plain bystander
    # clearance so deliberately tight placements stay plannable. Must stay
    # below Bullet's 0.02 contactBreakingThreshold. 0 disables (falls back
    # to the plain bystander clearance). Kept off globally because tight
    # workspaces (boil) cannot afford the margin; graze-sensitive envs
    # opt in per skill via SkillConfig.held_bystander_clearance (domino
    # uses 0.015).
    pybullet_birrt_held_bystander_clearance = 0.0
    # BiRRT replay tracking gate: a waypoint is re-commanded until every
    # arm joint is within this tolerance (radians) of it, so the executed
    # path stays on the collision-checked plan. Popping one waypoint per
    # control step regardless of tracking error lets the arm lag several
    # waypoints behind and cut corners - the EE tilted up to 0.28 rad off
    # the planned configs during a domino Place transport, swinging the
    # held domino centimetres past the planner's bystander clearance and
    # toppling a standing domino (run_20260717_230436 test task1). 0
    # disables the gate.
    pybullet_birrt_replay_track_tol = 0.03
    # Deadlock guard for the tracking gate: after this many consecutive
    # re-commands of the same waypoint, advance anyway (an unreachable
    # waypoint otherwise stalls the phase until the episode horizon).
    pybullet_birrt_replay_max_hold_steps = 10
    # Direct paths (Phase.direct_descend: a grasp or place descend) are
    # IK-chained straight Cartesian lines - lift to the higher of the two
    # heights, cross to the target xy, descend - sampled every this many
    # metres; the samples are the replayed waypoints, so this is also
    # the executed step. A joint-space segment traces an arc instead: a
    # bridge grasp descent bowed 26 mm off its vertical and set a finger
    # pad on top of the standing block it was to straddle (2026-09-07).
    pybullet_direct_path_step = 0.01
    # Consecutive samples of a direct path that differ by more than this
    # (radians) on any arm joint are a branch discontinuity the arm could
    # only execute as a sweep through the scene: the path is refused.
    pybullet_direct_path_max_joint_step = 0.5
    # Tracking-gate hold cap for a direct path's waypoints (see
    # pybullet_birrt_replay_max_hold_steps). A waypoint on a straight
    # descent that the arm cannot reach means it is blocked - a held
    # block on a neighbour's corner, a finger on the target's top - so
    # the phase reacts (Phase.on_blocked) instead of pressing on through
    # the remaining waypoints.
    pybullet_direct_path_max_hold_steps = 5
    pybullet_control_mode = "position"
    pybullet_max_vel_norm = 0.05
    # env -> robot -> quaternion
    pybullet_robot_ee_orns = defaultdict(
        # Fetch and Panda gripper down and parallel to x-axis by default.
        lambda: {
            "fetch": (0.5, -0.5, -0.5, -0.5),
            "mobile_fetch": (0.5, -0.5, -0.5, -0.5),
            "panda": (0.7071, 0.7071, 0.0, 0.0),
        },
        # In Blocks, Fetch gripper down since it's thin we don't need to
        # rotate 90 degrees.
        {
            "pybullet_blocks": {
                "fetch": (0.7071, 0.0, -0.7071, 0.0),
                "mobile_fetch": (0.7071, 0.0, -0.7071, 0.0),
                "panda": (0.7071, 0.7071, 0.0, 0.0),
            },
            "pybullet_balance": {
                "fetch": (0.7071, 0.0, -0.7071, 0.0),
                "mobile_fetch": (0.7071, 0.0, -0.7071, 0.0),
                "panda": (0.7071, 0.7071, 0.0, 0.0),
            }
        })
    pybullet_ik_validate = True
    # Kinematically pin welded assemblies while HELD. The rule layer's
    # contract for a rigid attachment ("the pair moves as one rigid
    # body" - commands.Attach) and the motion planner's carried-shape
    # model both promise rigidity, but JOINT_FIXED constraints are
    # enforced by capped iterative impulses and flex ~9-12 deg under a
    # carried load (scripts/weld_sag_probe.py; solver iterations buy
    # ~25%, constraint erp measurably nothing). With this flag, after
    # each step's dynamics every weld partner of the held body is
    # re-posed through the constraints' own declared frames and its
    # velocity zeroed - rigid by construction (probe: exactly 0 deg /
    # 0 mm) - while resting and released assemblies keep normal
    # constraint physics (plus any env re-anchoring machinery).
    pybullet_pin_held_weld_assemblies = False
    # Strength of the gripper-to-held-object JOINT_FIXED constraint
    # (PyBullet's maxForce); None keeps PyBullet's default of 500. The
    # default sags under a cantilevered payload: a welded span row
    # carried by an end block tilted 15.9 deg at the grasp with the far
    # block 55 mm low (Bridge four-span audit, 2026-09-13). The welds are
    # enforced at 10000 and pinned partners follow the held root
    # rigidly, so the grasp was the one compliant link of the carry.
    pybullet_grasp_max_force: Optional[float] = None
    # PyBullet ends a substep's solver loop early once its residual
    # estimate falls below this threshold; None keeps PyBullet's default
    # of 1e-7. The estimate can read near zero while the solve is
    # unfinished. When free bodies came inside the padded bounding boxes
    # of a carried assembly, the gripper-to-object constraint, the finger
    # contacts and the arm motors got almost no force for runs of
    # substeps: a welded span carried down toward two free-standing legs
    # turned 4 to 14 deg in the grasp with a 4 cm gap and no contact
    # (Bridge four-span test level, 2026-11-11). Thresholds of 1e-9 and
    # 1e-12 left the fault in place. 0 makes every substep run all of its
    # iterations, at no measured cost in step time.
    pybullet_solver_residual_threshold: Optional[float] = None

    # IKFast parameters
    ikfast_max_time = 0.05
    ikfast_max_candidates = 100
    ikfast_max_attempts = np.inf
    ikfast_max_distance = np.inf
    ikfast_norm = np.inf  # norm ord for np.linalg.norm

    # pddl blocks env parameters
    pddl_blocks_procedural_train_min_num_blocks = 3
    pddl_blocks_procedural_train_max_num_blocks = 4
    pddl_blocks_procedural_train_min_num_blocks_goal = 2
    pddl_blocks_procedural_train_max_num_blocks_goal = 3
    pddl_blocks_procedural_test_min_num_blocks = 5
    pddl_blocks_procedural_test_max_num_blocks = 6
    pddl_blocks_procedural_test_min_num_blocks_goal = 2
    pddl_blocks_procedural_test_max_num_blocks_goal = 5
    pddl_blocks_procedural_new_pile_prob = 0.5
    pddl_blocks_fixed_train_indices = list(range(1, 6))
    pddl_blocks_fixed_test_indices = list(range(6, 11))

    # pddl delivery env parameters
    pddl_delivery_procedural_train_min_num_locs = 5
    pddl_delivery_procedural_train_max_num_locs = 10
    pddl_delivery_procedural_train_min_want_locs = 2
    pddl_delivery_procedural_train_max_want_locs = 4
    pddl_delivery_procedural_train_min_extra_newspapers = 0
    pddl_delivery_procedural_train_max_extra_newspapers = 1
    pddl_delivery_procedural_test_min_num_locs = 31
    pddl_delivery_procedural_test_max_num_locs = 40
    pddl_delivery_procedural_test_min_want_locs = 20
    pddl_delivery_procedural_test_max_want_locs = 30
    pddl_delivery_procedural_test_min_extra_newspapers = 0
    pddl_delivery_procedural_test_max_extra_newspapers = 10
    pddl_easy_delivery_procedural_train_min_num_locs = 3
    pddl_easy_delivery_procedural_train_max_num_locs = 5
    pddl_easy_delivery_procedural_train_min_want_locs = 1
    pddl_easy_delivery_procedural_train_max_want_locs = 2
    pddl_easy_delivery_procedural_train_min_extra_newspapers = 0
    pddl_easy_delivery_procedural_train_max_extra_newspapers = 1
    pddl_easy_delivery_procedural_test_min_num_locs = 4
    pddl_easy_delivery_procedural_test_max_num_locs = 6
    pddl_easy_delivery_procedural_test_min_want_locs = 2
    pddl_easy_delivery_procedural_test_max_want_locs = 3
    pddl_easy_delivery_procedural_test_min_extra_newspapers = 0
    pddl_easy_delivery_procedural_test_max_extra_newspapers = 1

    # pddl spanner env parameters
    pddl_spanner_procedural_train_min_nuts = 1
    pddl_spanner_procedural_train_max_nuts = 3
    pddl_spanner_procedural_train_min_extra_spanners = 0
    pddl_spanner_procedural_train_max_extra_spanners = 2
    pddl_spanner_procedural_train_min_locs = 2
    pddl_spanner_procedural_train_max_locs = 4
    pddl_spanner_procedural_test_min_nuts = 10
    pddl_spanner_procedural_test_max_nuts = 20
    pddl_spanner_procedural_test_min_extra_spanners = 0
    pddl_spanner_procedural_test_max_extra_spanners = 10
    pddl_spanner_procedural_test_min_locs = 20
    pddl_spanner_procedural_test_max_locs = 30

    # pddl forest env parameters
    pddl_forest_procedural_train_min_size = 8
    pddl_forest_procedural_train_max_size = 10
    pddl_forest_procedural_test_min_size = 10
    pddl_forest_procedural_test_max_size = 12

    # pddl gripper and prefixed gripper env parameters
    pddl_gripper_procedural_train_min_num_rooms = 3
    pddl_gripper_procedural_train_max_num_rooms = 5
    pddl_gripper_procedural_train_min_num_balls = 1
    pddl_gripper_procedural_train_max_num_balls = 2
    pddl_gripper_procedural_test_min_num_rooms = 3
    pddl_gripper_procedural_test_max_num_rooms = 5
    pddl_gripper_procedural_test_min_num_balls = 1
    pddl_gripper_procedural_test_max_num_balls = 2

    # pddl ferry env parameters
    pddl_ferry_procedural_train_min_num_locs = 3
    pddl_ferry_procedural_train_max_num_locs = 5
    pddl_ferry_procedural_train_min_num_cars = 1
    pddl_ferry_procedural_train_max_num_cars = 2
    pddl_ferry_procedural_test_min_num_locs = 3
    pddl_ferry_procedural_test_max_num_locs = 5
    pddl_ferry_procedural_test_min_num_cars = 1
    pddl_ferry_procedural_test_max_num_cars = 2

    # pddl miconic env parameters
    pddl_miconic_procedural_train_min_buildings = 1
    pddl_miconic_procedural_train_max_buildings = 2
    pddl_miconic_procedural_train_min_floors = 3
    pddl_miconic_procedural_train_max_floors = 5
    pddl_miconic_procedural_train_min_passengers = 1
    pddl_miconic_procedural_train_max_passengers = 2
    pddl_miconic_procedural_test_min_buildings = 1
    pddl_miconic_procedural_test_max_buildings = 2
    pddl_miconic_procedural_test_min_floors = 3
    pddl_miconic_procedural_test_max_floors = 5
    pddl_miconic_procedural_test_min_passengers = 1
    pddl_miconic_procedural_test_max_passengers = 2

    # stick button env parameters
    stick_button_num_buttons_train = [1, 2]
    stick_button_num_buttons_test = [3, 4]
    stick_button_disable_angles = True
    stick_button_holder_scale = 0.1

    # screws env parameters
    screws_num_screws_train = [15, 20]
    screws_num_screws_test = [25, 30]

    # doors env parameters
    doors_room_map_size = 5
    doors_min_obstacles_per_room = 0
    doors_max_obstacles_per_room = 3
    doors_min_room_exists_frac = 0.25
    doors_max_room_exists_frac = 0.75
    doors_birrt_num_attempts = 10
    doors_birrt_num_iters = 100
    doors_birrt_smooth_amt = 50
    doors_draw_debug = False

    # doorknobs env parameters
    doorknobs_target_value = 0.75
    test_doors_room_map_size = 10

    # narrow_passage env parameters
    narrow_passage_open_door_refine_penalty = 0
    narrow_passage_door_width_padding_lb = 1e-4
    narrow_passage_door_width_padding_ub = 0.015
    narrow_passage_passage_width_padding_lb = 5e-4
    narrow_passage_passage_width_padding_ub = 2e-2
    narrow_passage_birrt_num_attempts = 10
    narrow_passage_birrt_num_iters = 100
    narrow_passage_birrt_smooth_amt = 50

    # exit_garage env parameters
    exit_garage_clear_refine_penalty = 0
    exit_garage_min_num_obstacles = 2
    exit_garage_max_num_obstacles = 3  # inclusive
    exit_garage_rrt_extend_fn_threshold = 1e-3
    exit_garage_rrt_num_control_samples = 100
    exit_garage_rrt_num_attempts = 3
    exit_garage_rrt_num_iters = 100
    exit_garage_rrt_sample_goal_eps = 0.1
    exit_garage_motion_planning_ignore_obstacles = False
    exit_garage_raise_environment_failure = False

    # skill phase parameters
    skill_phase_use_motion_planning = False
    # Which skill library get_gt_options builds for the PyBullet
    # continual envs. "composite" (the default) is each env's own
    # factory-built skills (PickJug, SwitchFaucetOn, Push, Release, ...),
    # task knowledge included. "primitive" is the domain-general library
    # of predicators/ground_truth_models/skill_factories/primitives.py -
    # MoveTo, MoveLinear, MoveUntilContact, Gripper, Wait - identical in
    # every env that implements GroundTruthOptionFactory.
    # get_primitive_skill_context, with the grasp points, push strokes
    # and release moments left to the agent. "general" is the level
    # between the two (skill_factories/general.py): the factories' own
    # MoveTo, Pick, Place, Push and Wait, with the same motion in every
    # env that supports the primitive library, and with the grasp,
    # release and push poses given as parameters.
    skill_library = "composite"
    # EE yaw relative to the pushed object's yaw during Push. None (the
    # default) takes it from the robot.
    skill_push_ee_yaw_offset = None
    # Whether a Push ends with the arm in one fixed joint posture, the one
    # it has when a level starts. The retreat alone brings back the hand's
    # position, not the seven joints, so how long the next skill takes
    # depends on what the arm did before. It only acts when skills plan
    # their motion.
    skill_push_end_at_home_joints = False
    # Place settle-stroke preload (N): when > 0, the guarded settle ends
    # at this much support normal force instead of first touch, pressing
    # the arm's position-control sag out against the support before the
    # release (see create_place_skill's settle_preload_force). 0 keeps
    # the first-touch behavior. Read by envs whose place skill enables
    # the settle stroke (currently pybullet_bridge).
    skill_place_settle_preload_force = 0.0

    # coffee env parameters
    coffee_num_cups_train = [1, 2]
    coffee_num_cups_test = [2, 3]
    coffee_jug_init_rot_amt = 2 * np.pi / 3
    coffee_rotated_jug_ratio = 0.5
    coffee_twist_sampler = True
    coffee_combined_move_and_twist_policy = False
    coffee_move_back_after_place_and_push = False
    coffee_jug_pickable_pred = False
    coffee_render_grid_world = False
    coffee_simple_tasks = False
    coffee_machine_have_light_bar = True
    coffee_machine_has_plug = False
    coffee_use_pixelated_jug = False
    coffee_plug_break_after_plugged_in = False
    coffee_fill_jug_gradually = False
    # Use skill-factory-based option implementations
    coffee_use_skill_factories = True

    # satellites env parameters
    satellites_num_sat_train = [2, 3]
    satellites_num_obj_train = [3, 4]
    satellites_num_sat_test = [3, 4]
    satellites_num_obj_test = [4, 5]

    # sokoban env parameters
    # use Sokoban-huge-v0 to show-off, the bottleneck is just the gym env
    # initialization and resetting. use Sokoban-small-v0 for tests
    sokoban_gym_name = "Sokoban-v0"

    # kitchen env parameters
    kitchen_use_perfect_samplers = False
    kitchen_goals = "all"
    kitchen_render_set_of_marks = False
    kitchen_use_combo_move_nsrts = False
    kitchen_randomize_init_state = False

    # sticky table env parameters
    sticky_table_num_tables = 5
    sticky_table_place_smooth_fall_prob = 0.95
    sticky_table_place_sticky_fall_prob = 0.05
    sticky_table_pick_success_prob = 0.9
    sticky_table_tricky_floor_place_sticky_fall_prob = 0.5
    sticky_table_num_tables = 5  # cannot be less than 3
    sticky_table_place_smooth_fall_prob = 0.6
    sticky_table_place_sticky_fall_prob = 0.00
    sticky_table_place_ball_fall_prob = 1.00
    sticky_table_pick_success_prob = 1.00
    sticky_table_num_sticky_tables = 1  # must be less than the num_tables

    # grid row env parameters
    grid_row_num_cells = 100

    # float
    float_water_level_doesnt_raise = False

    # domino
    domino_debug_layout = False
    domino_some_dominoes_are_connected = False
    domino_initialize_at_finished_state = True
    domino_use_domino_blocks_as_target = False
    domino_include_connected_predicate = False
    domino_has_glued_dominos = True
    domino_prune_actions = False  # Set to True to enable action pruning
    # Generate only straight sequences during training
    domino_only_straight_sequence_in_training = True
    domino_train_num_dominos = [2]
    domino_test_num_dominos = [3]
    domino_train_num_targets = [1]
    domino_test_num_targets = [1, 2]
    domino_train_num_pivots = [0]
    domino_test_num_pivots = [0]
    # Fraction of generated tasks that are L-shaped (contain one 90-degree
    # domino turn) rather than straight, shared by both task pipelines:
    # min-block generation fills its turn/straight quotas from it, and the
    # plain DominoTaskGenerator resamples each task's chain until it
    # contains (or avoids) a turn90 to meet the same quota, turn tasks
    # first. Turn tasks are the hard family (tighter topple reach ~0.11 vs
    # ~0.15 straight, corner-relay staging). 0.0 = all straight, 1.0 = all
    # turns. Split per task set: train tasks default to straight-only.
    domino_train_turn_ratio = 0.0
    domino_test_turn_ratio = 0.5
    domino_train_num_pos_x = 3
    domino_train_num_pos_y = 2
    domino_test_num_pos_x = 4  # 5 is too large for robot to reach sometimes
    domino_test_num_pos_y = 3
    domino_oracle_knows_glued_dominos = False
    # Use PlaceContinuous option instead of Place
    domino_use_continuous_place = False
    # When True, Push only targets the start block
    # (no domino arg)
    domino_restricted_push = False
    # Use skill_factories-based option implementations
    domino_use_skill_factories = True
    # --- real robot (any env driving a real arm; see
    # pybullet_helpers.real_robot_executor and .real_robot_bridge) -----------
    # When True, a RealRobotExecutor is attached to the executed env and its
    # rollouts drive the arm. Default False = safe dry-run (pure sim, no
    # motion).
    real_robot_execute = False
    # Construct the RealRobot without an arm: every method still runs (and the
    # gripper state is still tracked) but nothing moves. Only consulted when
    # real_robot_execute.
    real_robot_dry = False
    # Perception source handed to the RealRobot: "zed" (live cameras, held
    # open for the whole session), "scene_file" (replay domino_real_scene --
    # cameraless, but it always reports the captured layout), or "none" (no
    # cameras at all, blind open-loop run).
    real_robot_perception = "zed"
    # Look at the scene at each option boundary and correct the twin from what
    # was seen. This is the point of running on real hardware -- the learner
    # sees perceived transitions rather than the simulator's guesses.
    real_robot_observe_at_option_boundary = True
    # Ship the whole episode's motion in one batch once it has all been
    # simulated, instead of one option at a time as each is simulated. The arm
    # then runs the plan as one contiguous motion rather than idling through
    # the next option's motion planning. Mutually exclusive with
    # real_robot_observe_at_option_boundary: a boundary look has to happen
    # between the two options it separates, and here there is no such moment.
    # Off by default -- batching removes every natural stopping point, so a
    # bad plan runs to its end with the e-stop as the only intervention.
    real_robot_open_loop_episode = False
    # Record each episode's execution to an SVO take, for offline pose
    # estimation. Nothing is estimated during the run: the markerless pipeline
    # runs at roughly 3x real time, so a take is post-processed after the
    # episode that produced it. Mutually exclusive with a live "zed"
    # perception, which owns the same cameras.
    real_robot_record_episodes = False
    # Where takes are written; one directory per episode. Empty means
    # logs/zed_takes.
    real_robot_recording_dir = ""
    # HD720 is the resolution the markerless pipeline was measured on.
    real_robot_recording_resolution = "HD720"
    # 60, not 30: a real cascade's topple onsets came 6, 4 and 2 frames apart
    # at 30 fps, and those inter-domino intervals are what the friction fit is
    # scored on -- at 30 fps a one-frame detection error is half the shortest
    # interval. HD720 runs at 60, so the resolution is already paid for.
    real_robot_recording_fps = 60
    # Stop a take after this many frames per camera; 0 is unbounded. A guard
    # against a take nothing stops, not a disk-budget knob -- bundles are
    # ~48 MB now that depth is no longer stored.
    real_robot_recording_max_frames = 0
    # Rebuild each episode's task from a short markerless take instead of a
    # live look. The live "zed" perception is the MARKER pipeline, and the
    # markers are not resolvable at this camera distance, so this is how a
    # per-episode scene rebuild is served on this bench. Needs
    # real_robot_record_episodes: the snapshot is a second short take on the
    # recorder's already-open session, which is what keeps it from fighting the
    # episode recording for the cameras.
    real_robot_snapshot_rebuild = False
    # An earlier run's boxes.json, replayed as stage 2's prompt boxes. Empty
    # opens the drag window and waits for a human EVERY episode, which no
    # learning loop can sit through -- so this is what makes the rebuild
    # unattended.
    real_robot_snapshot_boxes_json = ""
    # Frames the snapshot exports. More than one is worth having: the fit seeds
    # each frame from the previous one.
    real_robot_snapshot_frames = 5
    # "contact" (z from the table) is right for a scene rebuild, where a human
    # has just arranged every domino upright on the table. "free" is for a
    # cascade, where dominoes come to rest on each other.
    real_robot_snapshot_z_mode = "contact"
    # Write the stage-2 box and stage-3 mask overlays. They are what show
    # whether a particular capture is trustworthy.
    real_robot_snapshot_viz = True
    # ZED serial the scene is fitted from. Markerless is single-camera (the
    # second's cloud is not fused). Empty uses the recorder's first serial.
    real_robot_snapshot_camera = ""
    # Run the markerless pipeline over each episode's take automatically, in
    # the background, and write a manifest saying which track belongs to which
    # episode. Off leaves the takes on disk for a human to process. The job is
    # launched when a take closes and joined at the end of the run, so it
    # overlaps the next episode's scene reset rather than the episode loop.
    real_robot_process_takes = False
    # Draw the pipeline's prompt boxes once at the start of the run, in a
    # drag window, instead of requiring real_robot_snapshot_boxes_json to have
    # been produced beforehand. One human interaction per RUN rather than per
    # take, which is what makes an otherwise-interactive pipeline usable in a
    # learning loop -- and valid because a fixed-plan replay trains and tests
    # on one arrangement. Needs a display; over SSH that means X forwarding.
    # Ignored when boxes are supplied by file.
    real_robot_pick_boxes_at_start = False
    # Open the take in front of the option with this name, instead of in
    # front of the whole batch. Only the cascade is scored, so the
    # pick-and-place that arranges the row is recorded for nothing -- and it
    # is most of the take: on run_20260818_092302 the push landed 107 s into
    # a 131 s track, and post-processing scales with frames, not seconds.
    #
    # It also puts the track's first frame at the arrangement the push acts
    # on. Track ids are matched to objects by position against the scored
    # segment's first state, and that segment begins AFTER the dominoes have
    # been placed -- so a take starting at the reset has its frame 0 showing
    # them ~130 mm from where the twin says they are, and the match fails.
    #
    # Empty records the whole batch, as every episode did before this
    # existed, and so does a name the episode never runs: too much video is
    # slow, but too little is an episode whose first topple happened off
    # camera, and the first onset is what every interval is measured from.
    real_robot_record_from_option = ""
    # Where the per-episode bundles and the run manifest are written. Empty
    # means logs/zed_tracks.
    real_robot_track_dir = ""
    # z from the table, as for a scene capture. The scored quantity is when
    # each domino STARTS to fall, and at that moment it is still standing on
    # the table, so the mode that constrains z there is the right one. "free"
    # fits z as a 5th parameter, which matters for the poses a cascade ends in
    # -- dominoes at rest on each other -- and those are not scored.
    real_robot_track_z_mode = "contact"
    # ZED serial the poses are fitted from. Markerless is single-camera -- the
    # second's cloud is not fused -- and the two are NOT interchangeable: on
    # hand-measured ground truth 30264679 is 6x better on orientation (1.03 deg
    # median against 6.29) while 32294776 tracks 99.9% of frames against 82%.
    # Empty takes the session's first serial, which is arbitrary rather than
    # considered.
    real_robot_track_camera = "30264679"
    # Drop the still lead-in and tail at stage 1, so SAM-2 never sees frames
    # where nothing happens. An episode take makes its own dead air: recording
    # starts at the reset and the twin then simulates every option with the arm
    # parked. Measured on run_20260817_162250 -- 420 s recorded, 268 s of arm
    # motion, so 152 s (36%, ~6.5k frames) was a static scene. Both of the
    # scan's failure modes keep frames rather than lose them.
    #
    # Needs BabyRobotPredicator's --trim-motion; a driver that predates it
    # ignores the request rather than failing, so this is safe to leave on
    # before the submodule has it.
    real_robot_trim_still_frames = True
    # Extra --trim-* flags for tuning the scan. Empty uses its own defaults;
    # check a window with `svo_to_bundle.py --trim-dry-run` before pinning one.
    real_robot_trim_args = ""
    # Stage-4 worker processes. 0 leaves the driver's own default, which is 16
    # -- sized for the machine it was tuned on, not for this one. Stage 4 is
    # the pipeline's largest step and it is cleanly core-limited: on a
    # 7773-frame take it ran 486 frames per worker in 364 s, which is 16.0
    # cores busy for the whole stage, on a 32-core box. Raising it is the one
    # speedup available without changing any code.
    #
    # Set it to the cores you are willing to give the pipeline, remembering it
    # runs in the BACKGROUND while the next episode executes -- taking every
    # core would starve the run that is driving the robot.
    real_robot_track_jobs = 0
    # Render stage 3's masks_overlay.mp4. It is a debugging aid nothing
    # downstream reads, and it is written BEFORE stage 4, so its cost lands
    # directly on the wait for the track rather than after it: 163 s of a
    # 1008 s pipeline, 16% of time-to-track, for a 120 MB file no fit opens.
    #
    # Worth turning back on when the tracks themselves look wrong -- the
    # overlay is how id swaps are spotted. Needs BabyRobotPredicator's
    # TRACK_VIZ; a driver that predates it renders the overlay anyway rather
    # than failing, so this is safe to set before the submodule has it.
    real_robot_track_viz = False
    # Dwell before a capture, so the dominoes come to rest after the motion.
    real_robot_settle_s = 0.5
    # How far (metres) the scene may be from where the twin predicted before
    # the disagreement is worth logging.
    real_robot_divergence_atol = 0.02
    # Write every option-boundary look to this directory as JSON: what was
    # perceived, what the twin predicted, and the per-object disagreement.
    # Empty disables it. The divergence WARNING only fires above tolerance, so
    # without this a run leaves no record of the looks that behaved -- and no
    # way to tell a systematic offset from one bad capture after the fact.
    real_robot_observation_dump_dir = ""
    # Plan file the "fixed_plan" explorer replays every episode, in
    # replay_plan.py's format. Lets the online loop be exercised without
    # paying for a planning explorer.
    fixed_plan_explorer_path = ""
    # Between episodes, home the arm and wait for a human to rearrange the
    # scene, then rebuild that episode's task from what the cameras then see.
    # False keeps the captured scene, which is what a fixed-plan
    # replay wants (rebuilding would change the objects the plan named).
    real_robot_human_reset = True
    # --- real-world domino scene (pybullet_domino_real env) ------------------
    # The reconstructed-scene JSON (robot_base frame) the pybullet_domino_real
    # env builds its single train/test task from; the env sizes its domino
    # component from this scene's role counts.
    domino_real_scene = ("/home/amberli/babyrobot/BabyRobotPredicator/"
                         "scenes/domino_straight.json")
    # Raw capture JSONs have no per-domino role, so roles are keyed by domino
    # id: the id of the start (green) domino and of the target (purple) domino;
    # every other domino is movable (blue). Ignored if the scene already carries
    # an explicit 'role' field per domino.
    domino_real_start_id = 6
    domino_real_target_id = 5
    # Real-scene geometry.
    domino_real_table_z = -0.041  # real table height in the robot base frame
    domino_real_robot_init_tilt = np.pi
    domino_real_robot_init_wrist = np.pi / 2
    domino_real_domino_dims = [0.15, 0.07,
                               0.029]  # (L, W, H) -> height,width,depth
    domino_real_decorate = True  # spawn extended-table tile + robot pedestal
    # Allow a task built from the scene JSON to be used while the cameras are
    # live. Off by default, and deliberately: the JSON's poses are a snapshot,
    # so planning against them while the arm works a scene nobody looked at
    # plans for a world that is not there -- silently, because the twin only
    # jumps to the truth at the first option boundary. Replaying a recorded
    # plan is the one case that wants it (the plan was written against those
    # poses), which is why replay_plan turns it on.
    real_robot_allow_captured_scene_task = False
    # Reach-limited "minimum-blocks" task mode: generate start/target pairs
    # spaced so that toppling requires bridging near the reach limit, and
    # attach each task a ``DominoEvaluator``. Success = toppling the target
    # via a legitimate cascade; each toppled blue costs domino_block_cost
    # reward, so a solver with a miscalibrated (too-high) reach model
    # over-reaches and fails, while an over-builder succeeds at lower
    # reward. K* (the minimum blues needed at the true friction) is stored
    # env-side on each EnvironmentTask (offline_task_metrics) for offline
    # metrics only - it never enters the criterion the solver is scored
    # against, and never reaches the agent-facing Task. Off by default
    # (existing behavior).
    domino_min_block_tasks = False
    # The "real" domino lateral friction the env runs at. Applied to the live
    # PyBullet bodies at env init via set_domino_physical_params and used when
    # computing K* for min-block tasks. Default matches the ClassVar (0.5), so
    # leaving it unset preserves existing behavior; lower it to make a
    # high-friction (no-learning) planner over-reach.
    domino_true_friction = 0.5
    # Friction for the *planning* base sim only — envs created with
    # skip_residual_dynamics=True (the approaches' base envs / option models),
    # the same flag that already denies planners the ground-truth delayed
    # dynamics. The eval env (main.py) is created without that flag and keeps
    # domino_true_friction. Either mismatch direction defeats an uncalibrated
    # planner on min-block tasks (the task filters are direction-aware):
    #   * ABOVE true friction: planner over-estimates reach -> UNDER-builds
    #     -> chain dies short of the target;
    #   * BELOW true friction: planner under-estimates reach -> OVER-builds
    #     -> target topples but the per-block reward cost (or, when the
    #     staged blue budget binds, an under-reaching build) penalizes it.
    # A sysID learner must recover the true value either way. None (default)
    # = planning sim uses domino_true_friction (no mismatch).
    domino_planning_friction: Optional[float] = None
    # Whether the real env's cascade verdict reads the engine's contacts:
    # when, from the winning push on, the only robot contact with a domino
    # is a fingertip on the pushed green, the real cascade stands with no
    # counterfactual replay, since a replay has no arm contact to remove.
    # Any other contact leaves the verdict to the replay. A knife-edge
    # link flips on the solver noise the replay's collision masks add:
    # round 31's seed 4 was rejected as "owed to the robot's body" though
    # only a fingertip touched the green. Rehearsals always replay, unless
    # rehearsal_contact_verdict is on.
    domino_contact_verdict = False
    # Whether a rollout in the agent's scene-built model gets the same rule
    # under domino_contact_verdict: the model notes what its robot touched
    # in each action, and a clean push needs no replay there either. Off:
    # a rehearsal always replays, and with the general skill library it
    # replays the canonical push, not the agent's.
    rehearsal_contact_verdict = False
    # Whether the Domino goal text under domino_contact_verdict adds that
    # a rehearsal always makes the replay. An arm with no rehearsal of the
    # harness turns it off, and its goal text states the rule alone.
    domino_goal_names_rehearsal = True
    # Start->target distance (metres) sampled per min-block task, uniformly
    # from [lo, hi]. Choose a range that lands K* in {1, 2} at the true
    # friction (calibrate with the reach probe). Two scalars (not a tuple) so
    # the value passes cleanly through the shell-based launch flag plumbing.
    domino_min_block_span_lo = 0.13
    domino_min_block_span_hi = 0.30
    # How many blue (movable) blocks to stage per min-block task. Must exceed
    # the largest expected K* so over-building is possible (and thus penalized
    # by the per-block reward cost) rather than budget-limited.
    domino_min_block_num_blues = 4
    # Per-blue-block cost in the DominoEvaluator's reward:
    # reward = 1.0 * (terminated AND certified) - cost * blues_toppled.
    # Must satisfy domino_block_cost * num_staged_blues < 1 so a
    # legitimate success always outscores any failure (the reward's sign
    # alone then separates them); the evaluator asserts this against the
    # min-block budget flag or, for plain chain tasks, the scene's actual
    # movable count. Public by design - the agent is told the
    # reward form; only the dynamics stay hidden. NOTE: as a domino_* flag
    # this enters the min-block task cache key, so tuning it regenerates
    # the cached tasks.
    domino_block_cost = 0.05
    # Directory for caching generated min-block tasks (with their simulated
    # K*). The cache key hashes the task-relevant CFG flags, the seed, AND
    # the domino env/skill source code, so tasks regenerate automatically
    # whenever the config or code changes. Lives with the other cached
    # datasets; note cluster prep (get_cmds_to_prep_repo) wipes SAVE_DIRS
    # including saved_datasets, so cluster runs regenerate once. Empty
    # string disables caching.
    domino_min_block_task_cache_dir = "saved_datasets/domino_min_block_tasks"
    # Turn-task leg bands: entry/exit leg lengths (metres) sampled uniformly
    # from [lo, hi] per attempt. None (default) = the legacy over_reach band
    # hardcoded in _make_turn_task (the low-friction arm); under_reach arms
    # MUST set these explicitly - the legacy under_reach band shipped
    # agent-intractable pair-corner tasks. Probe candidate bands whenever
    # the friction pair changes (the differentiating cells move with the
    # frictions), with scripts/domino_debug/probe_min_block_bands.py from
    # commit 72d7258ed.
    domino_min_block_turn_entry_lo: Optional[float] = None
    domino_min_block_turn_entry_hi: Optional[float] = None
    domino_min_block_turn_exit_lo: Optional[float] = None
    domino_min_block_turn_exit_hi: Optional[float] = None
    # Heavy-block (immovable obstacle) task type — the single switch for the
    # variant. A HEAVY gray domino-shaped block sits with natural alignment
    # in one of two shapes (mixed per domino_{train,test}_turn_ratio):
    #   * straight: start -> gray -> target on ONE line, all co-facing; the
    #     true solution is a half-circle swerve around the gray;
    #   * turn: an L whose believed-cheapest corner layout is found first,
    #     and the gray stands exactly where that natural corner blue would
    #     go; the true solution skips around it with an own corner.
    # The gray's true mass (DominoComponent.heavy_block_true_mass) makes it
    # untopple-able and unmovable, but planning sims believe it has normal
    # domino mass (env init sets the ``block_mass`` override), so the
    # believed-cheapest plan runs THROUGH the gray (a free link/corner) and
    # dies against it at execution. Run WITHOUT domino_planning_friction -
    # this task type isolates the MASS dimension. (2026-07-25: generation
    # verified at the default true friction 0.5 - turn lures and skip-around
    # detours both certify; an older note claimed corners cannot propagate
    # at 0.5, no longer true after the short-leg corner retune.) Reuses the
    # min-block machinery (DominoEvaluator; the offline k_star = the
    # STAGED blues: heavy tasks differentiate on topple-vs-not, and the
    # searched K* certifies solvability only — corner minima are
    # solver-history sensitive at the margin; quota loop, disk cache,
    # domino_min_block_num_blues); domino_min_block_tasks does not also
    # need to be set.
    domino_heavy_block_tasks = False

    # burger env parameters
    burger_render_set_of_marks = True
    # Which type of train/test tasks to generate. Options are "more_stacks",
    # "fatter_burger", "combo_burger".
    burger_no_move_task_type = "more_stacks"
    # Replace actual rendering with dummy rendering (black 16x16 image) to speed
    # up rendering -- used in testing or when debugging.
    burger_dummy_render = False
    # Number of test tasks where you start out holding a patty.
    burger_num_test_start_holding = 5

    # circuit
    circuit_light_doesnt_need_battery = False
    circuit_battery_in_box = False

    # fan env
    # Use skill-factory-based option implementations
    fan_use_skill_factories = True
    fan_fans_blow_opposite_direction = False
    fan_known_controls_relation = True
    fan_combine_switch_on_off = False
    fan_use_kinematic = False
    # The defaults below are the paper's Fan domain (scripts/configs/empiric
    # and the paper figures): a protected calibration tray for training, an
    # exposed L-shaped deck with a downhill ramp for the test, no walls, and
    # a 3 x 3 grid. HISTORICAL_ARENA_FLAGS in pybullet_fan.py turns the
    # transfers off and restores the walls and the 6 x 6 test grid of the
    # historical uniform/maze arena, whose tasks and physics are unchanged.
    fan_exposed_transfer = True
    # Inertial ball dynamics; requires exposed transfer.
    fan_inertial_transfer = True
    # A visible downhill ramp, with a protected training counterpart.
    fan_ramp_transfer = True
    # Visible elevation drop shared by training and test ramps, in metres.
    fan_ramp_rise = 0.003
    # Extra exposed landing length, without moving the target or adding walls.
    fan_ramp_landing_extension = 0.10
    # Additions to the last leg of the test course, both off by default.
    # A slot of this width, in metres, in front of the target deck.
    fan_test_slot_width = 0.0
    # A second downhill ramp of this length, in metres, in front of the
    # target deck (and of the slot, when there is one).
    fan_test_second_ramp_length = 0.0
    # The drop of that second ramp, in metres. At 0 it drops by fan_ramp_rise,
    # like the first ramp.
    fan_test_second_ramp_rise = 0.0
    # The length of the target deck, in metres, the same on every test level.
    # The deck then moves with the start row and the target stands 7 cm from
    # its near end. At 0 the deck ends at a fixed far edge, so its length
    # varies with the start row.
    fan_test_deck_length = 0.0
    # The training course with a short first deck, a short ramp and a long
    # second deck, inside the same fence: the lengths of the first deck and
    # of the ramp, in metres. The second deck fills the rest, and the target
    # stands near its middle. Set both, or leave both at 0 for the course with a
    # 0.32 m first deck, a 0.40 m ramp and a 0.38 m second deck. The test
    # course does not depend on them.
    fan_train_start_length = 0.0
    fan_train_ramp_length = 0.0
    # The drop of that short training ramp, in metres. At 0 it drops by
    # fan_ramp_rise, like the ramps of the test course.
    fan_train_ramp_rise = 0.0
    # Leave out the fence around the training course, so a ball that overshoots
    # falls, as on the test course. The test course does not depend on it.
    fan_train_open_edges = False
    # How far the ball starts from the outer end of that first deck, in metres.
    # At 0 it starts in the middle. A long first deck with the ball near its
    # outer end gives a long level roll before the ramp.
    fan_train_ball_inset = 0.0
    # Mirror the test course left to right: its first ramp then descends
    # toward -x, the opposite of the training level's ramp.
    fan_test_mirror_x = False
    # Give the target pad the rolling friction of the decks, so the pad
    # does not brake a rolling ball harder than the deck around it.
    fan_target_pad_rolls_as_deck = False
    # Stand the far fan row this many metres farther back on the ramp
    # course. At 0 a fan housing of that row stops a ball that overshoots
    # the last deck; from about 0.06 the ball rolls off the deck and falls.
    fan_far_row_setback = 0.0
    fan_train_num_pos_x = 3
    fan_train_num_pos_y = 3
    # The historical arena's test split was 6 x 6. The loc bounds in
    # pybullet_fan.py admit at most 10 x 9 cells at the 8 cm pitch, which
    # fills the arena up to the fan rows; the historical maze split used
    # that full grid.
    fan_test_num_pos_x = 3
    fan_test_num_pos_y = 3
    # The historical arena used [1] for training and [2, 3] for the test.
    fan_train_num_walls_per_task = [0]
    # Under "maze" generation this is the number of wall cells; the walls
    # are laid as straight segments (see fan_maze_max_segment_len).
    fan_test_num_walls_per_task = [0]
    # How ball, target and walls are laid out, per split:
    #   "uniform": ball, target and walls at uniformly random cells, kept
    #       only if a cardinal path exists (the historical generator);
    #   "maze": walls laid as straight segments that keep the free cells
    #       connected, then a ball/target pair whose best route needs at
    #       least fan_maze_min_segments straight runs (one per fan
    #       activation) and at least fan_maze_min_path_len cells.
    # Both default to the historical uniform generator; the Sept 16, 2026
    # Fan maze configs opt into "maze" for the test split explicitly.
    fan_train_task_generation = "uniform"
    fan_test_task_generation = "uniform"
    fan_maze_min_segments = 4
    fan_maze_min_path_len = 10
    fan_maze_max_segment_len = 4
    # When True, 3x3 grids use curated task generation: ball on an edge
    # cell, target axis-aligned two cells away, and a single wall placed
    # to block the direct path. When False, all grid sizes use uniform
    # random placement of ball, target, and walls.
    fan_3x3_strategic_task_gen = False

    # domino_fan env (combined domino + fan environment)
    domino_domino_on_stairs = False
    domino_fan_use_grid = True
    domino_fan_train_num_dominos = [3, 4]
    domino_fan_test_num_dominos = [5, 6]
    domino_fan_train_num_targets = [1]
    domino_fan_test_num_targets = [1, 2]
    domino_fan_train_num_walls = [2, 3]
    domino_fan_test_num_walls = [3, 4]
    domino_fan_train_grid_size = (5, 5)
    domino_fan_test_grid_size = (6, 6)
    # Fraction of tasks with ball goals vs domino goals
    domino_fan_ball_task_ratio = 0.5
    # Include ball in domino tasks (as obstacle)
    domino_fan_include_ball_in_domino_tasks = True
    # Include dominoes in ball tasks
    domino_fan_include_dominoes_in_ball_tasks = False
    # Tolerance for ball reaching target
    domino_fan_ball_position_tolerance = 0.04
    # Use kinematic ball movement (vs dynamic forces)
    domino_fan_use_kinematic = True
    # Include immovable glued dominoes
    domino_fan_has_glued_dominoes = False

    # boil env
    # Use skill-factory-based option implementations
    boil_use_skill_factories = True
    boil_use_constant_delay = False
    boil_use_normal_delay = True
    boil_use_cmp_delay = False
    boil_goal = "simple"  # Can also be "task_completed", "human_happy"
    # Require a simpler condition for human happy
    boil_goal_simple_human_happy = False
    boil_use_derived_predicates = True
    boil_require_jug_full_to_heatup = False
    boil_goal_require_burner_off = True
    boil_add_jug_reached_capacity_predicate = False
    boil_num_jugs_train = [1]
    boil_num_jugs_test = [1, 2]
    boil_num_burner_train = [1]
    boil_num_burner_test = [1]
    boil_water_fill_speed = 0.002
    # A jug is full when its water reaches the rim, so the overflow count
    # starts there. When False, a jug holds water to a fixed level that is
    # 3 cm above its rim.
    boil_jug_capacity_at_rim = False
    # Each jug's wall height is drawn uniformly from a range, per jug and
    # per task, and every jug carries it as its "height" feature. A jug is
    # then full at its own rim, and counts as filled at the same fraction
    # of its own capacity as the standard jug. Ranges are [low, high] in
    # metres; the standard jug is 0.12.
    boil_vary_jug_height = False
    boil_jug_height_range_train = [0.10, 0.12]
    boil_jug_height_range_test = [0.08, 0.12]
    # Start every jug on a shelf, a board held above the table, and not on
    # the table. boil_shelf_height is the height of the board's top face
    # above the table, in metres.
    boil_jugs_on_shelf = False
    boil_shelf_height = 0.15
    # A jug that is not held and drops by more than
    # boil_jug_break_drop metres breaks, which loses the level. Each jug
    # shows a "broken" feature.
    boil_jug_breaks_on_fall = False
    boil_jug_break_drop = 0.05
    # Overflow steps that spill nothing: the water that runs over a full jug
    # or onto the table shows up as a spill only after this many steps in
    # all. They are shared by every jug of the level. With 0 the first drop
    # counts.
    boil_spill_grace_steps = 20
    # End the level as lost at the first spill. When False, the level goes
    # on after a spill, although its goal can no longer be met.
    boil_spill_loses_level = False
    # JugAtFaucet: max distance (m) between the jug centre and the faucet
    # outlet for water to enter the jug. The burner uses 0.05. At 0.1 a
    # jug visibly beside the spout still filled, and an agent that found
    # such a rim point in training carried it to the test and spilled.
    boil_faucet_align_threshold = 0.05
    # Heat a jug loses per step while nothing heats it (off the burner,
    # burner off, held, or below the fill line). 0 keeps the heat for good,
    # so jugs can be boiled one after the other with no timing. Above 0, a
    # boiled jug that waits for a second one falls off the boil unless it
    # was heated past the boil point first.
    boil_heat_decay = 0.0
    # Hidden heat at which a jug boils over and spills, which loses the
    # level. None stops the heat at the boil point (1.0), so a jug can sit
    # on a lit burner for ever. With a value above 1.0 the heat keeps
    # rising past the boil point, where bubbling_level shows nothing new
    # (it is already 1), so the time to boil over has to be predicted.
    boil_boil_over_heat: Optional[float] = None
    # For the mobile_fetch robot: park the base (x-aligned to each reach
    # target, a stand-off in front in y) before reaching, so the arm reaches
    # straight forward at a comfortable distance instead of sideways over the
    # burner or fully extended. No-op for fixed bases. Set False to disable
    # (e.g. to isolate base-positioning effects).
    boil_mobile_base_park = True
    # Forward (y) stand-off distance for the parked base. Smaller = closer to
    # the target = more reach margin (incl. sideways switch push-through),
    # bounded by the table-clear y cap.
    boil_mobile_base_standoff = 0.45
    # Align the parked base x with the reach target x. True is best for picks
    # (straight approach avoids sweeping over the burner); False keeps the base
    # at the home x (diagonal approach) which leaves room for sideways switch
    # push-throughs.
    boil_mobile_base_align_x = True

    # busyboard env
    # Use skill-factory-based option implementations
    busyboard_use_skill_factories = True
    # Board size. Test boards are larger than train boards and EXTEND them:
    # every lamp of the smallest train board keeps its drive condition on
    # every board, and the buttons and lamps a test board adds are decoys or
    # a new lamp that goals only ever ask to keep dark. So what a learner
    # finds out about the train board is true at test; test asks whether it
    # trusts that on a busier board and leaves unfamiliar buttons alone.
    # Four training buttons rather than three: with every lamp an
    # interlock, three buttons have exactly three distinct pairs, so a
    # three-lamp board uses them all and no button setting lights two lamps
    # without lighting the third. Four buttons give six pairs and leave
    # room for goals that light two lamps and keep one dark.
    busyboard_num_buttons_train = [4]
    busyboard_num_buttons_test = [7, 8]
    busyboard_num_lamps_train = [3]
    busyboard_num_lamps_test = [4]
    # Fewest lamps a goal asks to be lit, per split. Test goals need at
    # least two, so solving one means composing two learned conditions
    # (and holding their shared buttons) rather than reproducing a single
    # training goal on a bigger board. Only core lamps can be lit targets,
    # so the count has to be realizable from the training lamps alone;
    # with every core lamp wired to core buttons, latching every core
    # button lights them all and keeps the extension lamp dark, so a
    # value up to the number of training lamps is always satisfiable.
    busyboard_min_lit_train = 1
    busyboard_min_lit_test = 2
    # Whether a test goal may ask for a lamp the training board never
    # showed to be lit. Off, an extension lamp is only ever a dark
    # target and leaving the unfamiliar buttons alone is always safe;
    # on, a test level can require a condition the agent has to find
    # among the buttons it never saw.
    busyboard_test_extension_lit = True
    # Probability that a lamp's drive is conjunctive (needs an "enabler"
    # button on as well as its driver). This is the many-to-one relation
    # that undirected play confounds. At 1.0 every lamp is an interlock,
    # so every goal needs a combination of buttons rather than a single
    # press; 0.5 mixes plain and conjunctive drives; 0.0 ablates the
    # interlock and recovers a one-to-one board.
    busyboard_interlock_prob = 1.0
    # Given a conjunctive drive, the probability that it needs TWO
    # enablers (a three-input condition) rather than one.
    busyboard_double_enabler_prob = 0.5
    # Probability that a lamp has an inhibitor: a button that must stay
    # OFF for the lamp to respond. With one, "press everything" is never
    # a solution even for a single lamp.
    busyboard_inhibitor_prob = 0.5
    # Probability that a core (training) lamp's inhibitor is a button the
    # training board does not have. The rule learned in training stays
    # true at test while that button stays off; pressing it, as a policy
    # that probes every button does, breaks the lamp.
    busyboard_extension_inhibitor_prob = 0.5
    # The arming latch: a lamp responds to its driver only if the driver
    # was pressed while every enabler was already on, and is disarmed
    # when the driver goes off. The board is then not a function of the
    # button setting - the same setting reached in two orders behaves
    # differently - which is what makes a model with state necessary.
    # False ablates the latch: a lamp is driven whenever its buttons are.
    busyboard_latch = True
    # Driving more than this many lamps at once trips the breaker: every
    # charge drops to zero and nothing charges until every button has
    # been released. Test goals ask for at least busyboard_min_lit_test
    # lamps lit, so the limit must be at least that. 0 disables it.
    busyboard_breaker_limit = 2
    # One wiring per run (extended onto each board size) rather than a fresh
    # one per task. True is what today's fitting stack supports: PARAM_SPECS
    # resolves once, before any task is chosen, so a hidden quantity that
    # varied per task would have no home in a fitted model. False is the
    # harder setting held in reserve - a model whose STRUCTURE is
    # re-identified every episode by a policy that experiments before it
    # commits - and needs a per-task parameter scope and a belief simulator
    # that can represent an unknown wiring.
    busyboard_fixed_wiring = True
    # Decorrelates the wiring draw from every other use of CFG.seed, so
    # changing the wiring does not also reshuffle the task distribution.
    busyboard_wiring_salt = 7919
    # Hidden charge accumulated / bled per low-level step. A lamp is slow to
    # light and quick to die: the build-up delay is what makes a naive
    # press-and-look policy mis-attribute causes, and the fast decay is what
    # keeps plans short. Calibrated against the measured cost of a button
    # operation on this board (~22 low-level steps for a press or release):
    # a lamp lights after ~48 driven steps, so roughly two button operations
    # pass between a cause and its visible effect and a press-then-press
    # sequence genuinely confounds which press was responsible. Full decay
    # takes ~20 steps, under one button operation, so undoing is cheap.
    busyboard_charge_rate = 0.017
    busyboard_decay_rate = 0.05
    # Rejection-sampling budget for finding a wiring plus a goal assignment
    # that some button setting realizes exactly.
    busyboard_max_sampling_attempts = 200

    # ice rink env
    # Tiles per rink. Test rinks carry more tiles, so more paths cross a
    # tile or the patch; the materials keep their colours and friction.
    icerink_num_tiles_train = [2]
    icerink_num_tiles_test = [3]
    # Sliding friction per material, in palette order (blue ice, black
    # rubber, green felt, grey steel). The learning target: a tile's
    # travel from one push is v^2 / (2 mu g), so blue reaches a wall from
    # anywhere, black stops within a hand's width, green and grey in
    # between. The base sim gives every tile 0.1.
    icerink_material_frictions = [0.03, 0.35, 0.12, 0.06]
    # The dark strip: a tile crossing it is braked by this much extra
    # friction (a coefficient, on top of its own). False disables the
    # strip's effect.
    icerink_patch = True
    icerink_patch_friction = 0.25
    # The push skill's speed parameter: the gripper moves through the
    # stroke at this many m/s and the tile leaves at about that speed.
    # The range is what the arm tracks on this rink: travel grows with
    # the commanded speed up to about 0.38 m/s and collapses above it
    # (the position-controlled stroke lags and strikes late). The task
    # generator draws a tile's target from a speed in the range, and the
    # oracle's sampler searches it.
    icerink_push_speed_range = [0.15, 0.38]
    # Approach distance and contact height (the push skill's first two
    # parameters) the generator's and the oracle's probes use.
    icerink_push_approach = 0.07
    icerink_push_contact_z = 0.03
    # A tile is at rest below this planar speed (m/s), and a level is won
    # only once every tile is.
    icerink_settle_speed = 0.01
    # A tile is on a target when both centre offsets are within this.
    icerink_on_tol = 0.03
    # Cap on a slide probe's env actions.
    icerink_probe_max_steps = 150
    # Rejection-sampling budget for a rink whose every tile has a
    # single-push target.
    icerink_max_sampling_attempts = 300

    # launcher env
    # Blocks in the tower. Test towers are taller and farther, with
    # fewer spare balls.
    launcher_num_blocks_train = [2]
    launcher_num_blocks_test = [3]
    launcher_stand_x_train = [0.84, 0.92]
    launcher_stand_x_test = [0.88, 0.98]
    launcher_balls_left_train = 3
    launcher_balls_left_test = 1
    # The launch law: the ball leaves the muzzle at spring_k times the
    # deepest compression reached, in m/s per metre. The learning target.
    launcher_spring_k = 24.0
    # A snap from less compression than this fires nothing.
    launcher_min_compression = 0.01
    # Mass per block material, in palette order (wood, stone). The base
    # sim gives every block 0.3 kg.
    launcher_block_masses = [0.12, 0.8]
    # The ball is at rest below this speed (m/s).
    launcher_settle_speed = 0.02
    # The push skill's approach and contact-height parameters the probes
    # use on the handle.
    launcher_push_approach = 0.07
    launcher_push_contact_z = 0.012
    launcher_probe_max_steps = 200
    launcher_max_sampling_attempts = 60

    # magnets env
    # Pieces on the mat. Test mats carry more pieces; the colours keep
    # their polarity and range.
    magnets_num_pieces_train = [2]
    magnets_num_pieces_test = [3]
    # Per colour, in palette order (red, blue, green, yellow): +1 if the
    # wand pulls the colour, -1 if it pushes it; and the range (metres
    # from the point under the tip) within which the colour moves. The
    # learning target.
    magnets_polarities = [1, 1, -1, 1]
    magnets_ranges = [0.10, 0.06, 0.08, 0.13]
    # Speed law shared by every colour: a piece right at the edge of its
    # range is still, one under the tip would move at max_speed, and it
    # stops inside the dead zone.
    magnets_max_speed = 0.25
    magnets_dead_zone = 0.008
    # The field only acts on pieces within this height below the tip.
    magnets_field_height = 0.10
    # A piece is in a slot when both centre offsets are within this (a
    # carried piece settles within the dead zone of a tip that itself
    # stops within the hover's tolerance).
    magnets_in_tol = 0.03
    # The tip is over a piece when their ground points are this close.
    magnets_over_tol = 0.02
    magnets_settle_speed = 0.01
    magnets_probe_max_steps = 300
    magnets_max_sampling_attempts = 60

    # balloons env
    # Balloons in the rack and box colours per split. A test level holds
    # the whole palette in its rack, one more balloon than any train
    # level; its box is a material training showed (the train levels
    # together cover both materials and every colour, see
    # PyBulletBalloonsEnv._make_tasks). The teak box (index 2) has no
    # level the generator accepts under the ceiling with these lifts.
    balloons_num_balloons_train = [2, 3]
    balloons_num_balloons_test = [4]
    balloons_box_colors_train = [0, 1]
    balloons_box_colors_test = [0, 1]
    # Lift per balloon colour at table height, in newtons, palette order
    # (red, blue, green, gold); it fades linearly to zero this many
    # metres above the table. The learning target, with the box masses
    # (pine, oak, kilograms) and the air's drag.
    balloons_lifts = [0.35, 0.5, 0.7, 1.0]
    balloons_fade_height = 0.8
    balloons_box_masses = [0.05, 0.08, 0.11]
    # The air's drag (linear damping). Low enough that the fading lift
    # makes the box an underdamped oscillator: it overshoots its
    # equilibrium on the way up, and an in-band subset can overshoot into
    # the ceiling and burst. The overshoot is set by this drag, which the
    # rest height does not reveal, so identifying the safe subset needs a
    # fitted dynamics model, not a static reading. The learning target,
    # with the lifts and box masses.
    balloons_drag = 2.2
    # Whether the goal text gives the band's two heights with four decimals
    # in place of two. The band is 5 cm high, and two decimals can put each
    # edge up to 5 mm from where the text says. The band's own features
    # carry the exact heights either way.
    balloons_goal_text_band_decimals = False
    # Half the band's height.
    # Match the scene and sampling controls used in the frozen MB/MF sweep.
    balloons_scene = "chute"
    balloons_task_generation = "validated"
    # Attach every lone balloon at the centre of the box top. When False, the
    # balloons attach side by side, by rack place, and one that is too weak to
    # lift the box can still tip it and drag it against the chute wall.
    balloons_centred_pull = False
    # Stand two fixed walls beside the column in which the box rises. They
    # touch only the box. With ``balloons_centred_pull`` the box rises
    # straight and does not need them. When False, the chute scene has no
    # walls; the ceiling, the bands and the levels stay the same.
    balloons_side_walls = True
    # Redraw the training levels until the heights at which their boxes can
    # hang pin down every colour's pull relative to every box's weight. The
    # racks then share a colour across the boxes. When False, two racks may
    # share none, and nothing links the weight of one box to the other's.
    balloons_train_rests_identify_pulls = False
    # For that test: the error of one rest height (m), about 25 readings with
    # 1 cm of noise, and the largest error of a pull-to-weight ratio.
    balloons_identify_height_error = 0.002
    balloons_identify_max_error = 0.15
    # Move or reject a test band that holds a height at which training can
    # show the same box hanging, in the simulator, or that comes within
    # ``balloons_shown_rest_gap`` (m) of one. When False, a set of balloons
    # measured in training can win the test level.
    balloons_test_hides_shown_rests = False
    balloons_shown_rest_gap = 0.005
    # Make one training level hang the test level's box about as high as the
    # test level's reference does, with balloons that do not win the test
    # level: at most ``balloons_train_reach_gap`` (m) lower. That training
    # level's band is centred there. The test band moves only when no
    # training rack fits it as drawn. When False, training may show the box
    # only well below the height that the test level needs.
    balloons_train_reaches_test_height = False
    balloons_train_reach_gap = 0.03
    # Give the test level a single winning set of colours that has room to
    # spare: it hangs the box at least ``balloons_test_win_margin`` (m) inside
    # each edge of the band, and every other set of the rack hangs it at least
    # ``balloons_test_miss_margin`` outside, or bursts. At most one balloon of
    # the drawn rack changes, and the band moves by at most
    # ``balloons_test_margin_max_shift``. Needs
    # ``balloons_train_reaches_test_height``. When False, a set may win or
    # miss by a few millimetres.
    balloons_test_clear_margins = False
    balloons_test_win_margin = 0.018
    balloons_test_miss_margin = 0.015
    balloons_test_margin_max_shift = 0.03
    # The test level that ``balloons_test_clear_margins`` gives to a seed in
    # place of the one near its drawn level: (box colour, balloon colours in
    # rack order, band floor in m). A drawn test rack always holds each of the
    # four colours once, so the draws have few different problems, and
    # seeds 3 and 4 repeat those of seeds 1 and 0. These levels pass the same
    # checks as the others. Seeds that are not listed keep the near level.
    balloons_test_level_of_seed: Dict[int, Tuple[int, List[int], float]] = {
        3: (1, [2, 3, 0, 2], 0.807),
        4: (1, [3, 3, 0, 3], 0.858),
    }
    balloons_hatch_box_half_extents = [0.10, 0.035, 0.018]
    balloons_hatch_attach_span = 0.09
    balloons_hatch_half_gap = 0.085
    balloons_hatch_offset_x = 0.012
    balloons_hatch_z = 0.57
    balloons_hatch_half_thickness = 0.008
    balloons_hatch_panel_half_width = 0.16
    balloons_hatch_half_depth = 0.16
    balloons_band_half = 0.025
    # The least distance (m) that a test level's reference release, run
    # with the real skills, rests the box inside each edge of the band.
    # Without it a level is accepted whose only winning release rests the
    # box a fraction of a millimetre inside (seed 1's composition test
    # level rested it 0.2 mm above the floor), so a model a few
    # millimetres low rejects the one winning release.
    balloons_test_rest_margin = 0.005
    # The box is at rest below this speed (m/s).
    balloons_goal_dwell_steps = 25
    balloons_settle_speed = 0.01
    # The level is won only after the box has hung at rest inside the band
    # for this many consecutive environment steps. A single-frame check
    # (dwell 1) lets a swinging box win at a turning point whose peak
    # pokes into the band while its rest height lies outside it; the
    # compose_r1 pilots on Sept 16, 2026 won a train level that way.
    balloons_goal_dwell_steps = 25
    # The push skill's approach and contact-height parameters that open
    # a clip, for the oracle's and the generator's probes.
    balloons_push_approach = 0.07
    balloons_push_contact_z = 0.05
    balloons_probe_max_steps = 400
    # Consecutive low-speed, stable-position frames to classify a non-goal rest.
    # Success still follows the evaluator on each individual frame.
    balloons_probe_rest_steps = 20
    balloons_probe_rest_tol = 1e-4
    # Test levels need two subsets in one band with only one overshoot-safe,
    # a rarer draw than a single in-band subset, so allow more attempts.
    balloons_max_sampling_attempts = 80
    # Optional strict contact challenge. Require sustained off-target rest
    # with vertical load on the chute wall; timeouts and turning points do
    # not establish a jam. This can exhaust task sampling under some physics.
    # Default generation also permits witnessed overshoot/burst decoys.
    # Corrected task selection changes seeded levels; keep old experiments
    # on their frozen generator when comparing agent changes.
    balloons_require_jam_decoy = False
    balloons_contact_height_tol = 0.02
    # Every test level is a composition level (pybullet_balloons module
    # doc): the answer composes measured lifts instead of repeating a
    # rest height training showed, and the weakest-first release bursts.
    # The old single-rest-height generator was removed on Sept 17, 2026;
    # compare only cohorts generated by the same code.
    # Bundle test levels (pybullet_balloons module doc): the test rack ties
    # its balloons into bundles of these sizes, one clip per bundle, so a
    # clip frees several balloons at once and there is no single weak
    # balloon to trim with. Empty keeps one clip per balloon. A rack larger
    # than the palette repeats colours. Every size should be two or more:
    # a single reintroduces a safe, training-measured first cut.
    balloons_test_bundle_sizes: List[int] = []

    # crane env
    # Cable lengths and crate colours per split. Test levels bring a
    # longer cable and a crate material the training levels never show.
    crane_length_train = [0.5, 0.55]
    crane_length_test = [0.65, 0.7]
    crane_crate_colors_train = [0, 1]
    crane_crate_colors_test = [0, 1, 2]
    # Where the crate stands along the lane from the ball's rest
    # position, where the lane runs across the table, and the bin pad's
    # half length along the lane.
    crane_gap_range = [0.20, 0.23]
    crane_lane_y_range = [1.24, 1.36]
    crane_bin_half = 0.06
    # The learning target: mass (kilograms) and table friction of each
    # crate material, palette order (foam, iron, stone), and the air's
    # drag on the swinging ball (the engine's linear damping).
    crane_crate_masses = [0.06, 0.3, 0.45]
    crane_crate_frictions = [0.25, 0.15, 0.12]
    crane_swing_damping = 0.02
    # How far the Pull skill can draw the ball back, in metres.
    crane_pull_range = [0.10, 0.26]
    # The crate and the ball are still below this speed (m/s).
    crane_settle_speed = 0.02
    # The push skill's approach and contact-height parameters for the
    # oracle's and the generator's swings.
    # Leave room for the open fingertips during the descent beside the ram.
    crane_push_approach = 0.10
    crane_push_contact_z = 0.0
    crane_probe_max_steps = 300
    crane_max_sampling_attempts = 30

    # parameters for random options approach
    random_options_max_tries = 100

    # Step cap on a single Wait in every domain (see
    # option_policy_to_policy and wait_rollout_step_cap). A Wait ends at
    # its requested count, its annotated target atoms, an atom change, or
    # this cap, whichever comes first; reaching the cap is a normal stop,
    # not a failure. The Wait skill never inspects the physical scene, so
    # an agent that needs a longer wait asks for it explicitly with
    # ``Wait(robot)[n]`` and chains waits. 200 covers the longest wait
    # any agent issued in the September 2026 noisy sweep (a 200-step
    # fan wait) and the bridge cure tail (cure_threshold 25 plus ~60
    # steps of cure-start stagger, previously capped at 120).
    wait_option_max_steps = 200

    # option model parameters
    option_model_terminate_on_repeat = True
    # Whether that stuck check also asks that the robot's joints did not
    # move, for states that carry them. The observed features compare to
    # three decimals, and an arm that carries a load moved its hand by
    # less than a millimetre a step at the end of a Move phase while its
    # joints still turned by 2 to 3 milliradians (round bal2, Balance
    # seed 1: MoveTo "got stuck" after 9 actions and finishes in 16).
    option_model_stuck_check_joints = True
    # Whether the option model gives a skill a start state that carries
    # the rigid attachments its simulator holds there. Without them the
    # first plan after every reset took the welded partners of a held
    # body for loose obstacles.
    option_model_carry_attachments = True
    option_model_use_gui = False

    # parameters for abstract GNN approach
    gnn_num_message_passing = 3
    gnn_layer_size = 16
    gnn_learning_rate = 1e-3
    gnn_weight_decay = 0
    gnn_num_epochs = 25000
    gnn_batch_size = 128
    gnn_do_normalization = False  # performs worse in Cover when True
    gnn_use_validation_set = True

    # parameters for GNN option policy approach
    gnn_option_policy_solve_with_shooting = True
    gnn_option_policy_shooting_variance = 0.1
    gnn_option_policy_shooting_max_samples = 100

    # parameters for metacontroller approaches
    metacontroller_max_samples = 100

    # parameters for PG3 approach
    pg3_heuristic = "policy_guided"
    pg3_search_method = "hill_climbing"
    pg3_task_planning_heuristic = "lmcut"
    pg3_gbfs_max_expansions = 100
    pg3_hc_enforced_depth = 0
    pg3_max_policy_guided_rollout = 50
    pg3_plan_compare_inapplicable_cost = 0.99
    pg3_add_condition_allow_new_vars = True
    pg3_max_analogies = 5

    # parameters for PG3 init approach
    # These need to be overridden via command line
    pg3_init_policy = None
    pg3_init_base_env = None

    # parameters for NSRT reinforcement learning approach
    nsrt_rl_reward_epsilon = 1e-2  # reward if in epsilon-ball from subgoal
    nsrt_rl_pos_reward = 0
    nsrt_rl_neg_reward = -1
    nsrt_rl_option_learner = "dummy_rl"
    nsrt_rl_valid_reward_steps_threshold = 10

    # parameters for large language models
    pretrained_model_prompt_cache_dir = "pretrained_model_cache"
    llm_openai_max_response_tokens = 700
    llm_use_cache_only = False
    llm_model_name = "text-curie-001"  # "text-davinci-002"
    llm_temperature = 0.5
    llm_num_completions = 1
    # supported provider: "google", "openai", or "openrouter"
    pretrained_model_service_provider = "openai"

    # parameters for vision language models
    # gemini-1.5-pro-latest, gpt-4-turbo, gpt-4o
    vlm_model_name = "gemini-pro-vision"
    vlm_temperature = 0.0
    vlm_num_completions = 1
    vlm_include_cropped_images = False
    use_hardcoded_vlm_atom_proposals = False
    vlm_double_check_output = False

    # parameters for the vlm_open_loop planning approach
    vlm_open_loop_use_training_demos = False
    vlm_open_loop_no_image = False  # Use object-centric state

    # parameters for the human_option_control_approach
    human_option_control_approach_use_scripted_option = False
    human_option_control_approach_use_all_options = False
    scripted_option_dir = "scripted_options"
    script_option_file_name = "scripted_plan.txt"

    # parameters for the human_low_level_control_approach
    # Note: actual movement is limited by pybullet_max_vel_norm (default 0.05)
    # For faster response, also increase pybullet_max_vel_norm
    human_control_move_speed = 0.15  # meters per step (target delta)
    human_control_rot_speed = 0.2  # radians per step

    # SeSamE parameters
    sesame_task_planner = "astar"  # "astar" or "fdopt" or "fdsat"
    sesame_task_planning_heuristic = "lmcut"
    sesame_allow_waits = True  # recommended to keep this False if using replays
    sesame_check_expected_atoms = True
    sesame_use_necessary_atoms = True
    sesame_use_visited_state_set = False
    # The algorithm used for grounding the planning problem. Choices are
    # "naive" or "fd_translator". The former does a type-aware cross product
    # of operators and objects to obtain ground operators, while the latter
    # calls Fast Downward's translator to produce an SAS task, then extracts
    # the ground operators from that. The latter is preferable when grounding
    # is a bottleneck in your environment, but will not work when operators
    # with no effects need to be part of the ground planning problem, like the
    # OpenLid() operator in painting. So, we'll keep the former as the
    # default.
    sesame_grounder = "naive"
    sesame_check_static_object_changes = False
    # Warning: making this tolerance any lower breaks pybullet_blocks.
    sesame_static_object_change_tol = 1e-3
    # If True, then bilevel planning approaches will run task planning only,
    # and then greedily sample and execute in the environment. This avoids the
    # need for a simulator. In the future, we could check to see if the
    # observed states match (at the abstract level) the expected states, and
    # replan if not. But for now, we just execute each step without checking.
    bilevel_plan_without_sim = False
    planning_filter_unreachable_nsrt = True
    planning_check_dr_reachable = True
    no_repeated_arguments_in_grounding = False
    # If True, replace per-attempt backtracking and option-execution log
    # output with a tqdm progress bar during run_backtracking_refinement.
    # Suppresses DEBUG/INFO/WARNING/ERROR on all handlers (terminal + log
    # files) for the duration of the search; only CRITICAL passes through.
    refinement_progress_bar = True

    # evaluation parameters
    log_dir = "logs"
    results_dir = "results"
    eval_trajectories_dir = "eval_trajectories"
    approach_dir = "saved_approaches"
    data_dir = "saved_datasets"
    video_dir = "videos"
    image_dir = "images"
    # Run-scoped subdir (approach/experiment_id/seed<N>/run_<timestamp>/) that
    # video_dir mirrors from the log dir, so two runs sharing a config write to
    # separate dirs instead of overwriting each other's videos. Set by
    # utils.configure_logging; stays empty when there is no log dir (ad-hoc
    # scripts, unit tests), which keeps writing flat as before.
    run_subdir = ""
    # How many runs of one approach/experiment_id/seed keep their videos. Those
    # run dirs no longer overwrite each other, so save_video prunes the oldest
    # instead, reclaiming space when an arm is re-run much as overwriting used
    # to. 0 disables pruning and lets videos accumulate forever.
    video_max_runs_kept = 3
    video_fps = 2
    failure_video_mode = "longest_only"
    terminate_on_goal_reached = True
    keep_failed_demos = False  # For saving videos
    terminate_on_goal_reached_and_option_terminated = False
    env_has_impossible_goals = False

    # dataset parameters
    # For learning-based approaches, the data collection timeout for planning.
    # If -1, defaults to CFG.timeout.
    offline_data_planning_timeout = -1
    # If "default", defaults to CFG.task_planning_heuristic.
    offline_data_task_planning_heuristic = "default"
    # If -1, defaults to CFG.sesame_max_skeletons_optimized.
    offline_data_max_skeletons_optimized = -1
    # Number of replays used when offline_data_method is replay-based.
    offline_data_num_replays = 500
    # Default to bilevel_plan_without_sim.
    offline_data_bilevel_plan_without_sim = None

    # teacher dataset parameters
    # Number of positive examples and negative examples per predicate.
    teacher_dataset_num_examples = 1

    # NSRT learning parameters
    min_data_for_nsrt = 0
    min_perc_data_for_nsrt = 0
    data_orderings_to_search = 1  # NSRT learning data ordering parameters
    # STRIPS learning algorithm. See get_name() functions in the directory
    # nsrt_learning/strips_learning/ for valid settings.
    strips_learner = "cluster_and_intersect"
    clustering_learner_check_effect_equality = True
    disable_harmlessness_check = False  # some methods may want this to be True
    enable_harmless_op_pruning = False  # some methods may want this to be True
    precondition_soft_intersection_threshold_percent = 0.8  # between 0 and 1
    backchaining_check_intermediate_harmlessness = False
    pnad_search_without_del = False
    pnad_search_timeout = 10.0
    compute_sidelining_objective_value = False
    clustering_learner_true_pos_weight = 10
    clustering_learner_false_pos_weight = 1
    cluster_and_intersect_prederror_max_groundings = 10
    cluster_and_search_inner_search_max_expansions = 2500
    cluster_and_search_inner_search_timeout = 30
    cluster_and_search_score_func_max_groundings = 10000
    cluster_and_search_var_count_weight = 0.1
    cluster_and_search_precon_size_weight = 0.01
    cluster_and_search_llm_propose_batch_size = 4
    cluster_and_intersect_prune_low_data_pnads = False
    # If cluster_and_intersect_prune_low_data_pnads is set to True, PNADs must
    # have at least this fraction of the segments produced by the option that is
    # associated with their PNAD in order to not be pruned during operator
    # learning.
    cluster_and_intersect_min_datastore_fraction = 0.0
    cluster_and_intersect_soft_intersection_for_preconditions = False
    find_best_matching_pnad_skip_if_effect_not_subset = True
    exogenous_process_learner = "cluster_and_intersect"
    exogenous_process_learner_do_intersect = False
    only_learn_exogenous_processes = False
    learn_process_parameters = False
    use_empirical_init_for_vi_params = False
    pause_after_process_learning_for_inspection = False
    learnable_delay_distribution = "cmp"  # "constant", "cmp", "normal"
    process_learner_check_false_positives = False
    cluster_and_search_process_learner_parallel_condition = True
    cluster_and_search_process_learner_parallel_pnad = False
    process_learner_ablate_bayes = False
    cluster_and_search_process_learner_llm_select_condition = False
    cluster_and_search_process_learner_llm_rank_atoms = False
    cluster_and_search_process_learner_llm_propose_top_conditions = False
    process_learner_llm_atom_ranking_max_atoms = 10
    process_learner_llm_propose_conditions_k = 5
    cluster_and_search_vi_steps = 200
    cluster_search_max_workers = -1
    # "all", "top_consistent"
    cluster_and_inverse_planning_candidates = \
        "top_consistent"
    # "number", "percentage", "cost",
    # "percentage_cost"
    cluster_and_inverse_planning_top_consistent_method \
        = "percentage"
    cluster_and_inverse_planning_top_consistent_num = \
        -1
    # percentage of top consistent candidates to use
    cluster_and_inverse_planning_top_p_percent = 3
    cluster_and_inverse_planning_top_consistent_max_cost = 3
    cluster_process_learner_top_n_conditions = -1
    process_scoring_method = "data_likelihood"  # "count_fp", "data_likelihood"
    process_condition_search_complexity_weight = 1e-4
    process_param_learning_num_steps = 200
    process_param_learning_use_empirical = False
    process_param_learning_patience = None
    process_param_learning_batch_size = 16
    process_learning_use_empirical = False
    process_condition_search_prune_with_fp_count = False
    process_learning_learn_strength = True
    # Physical core vs logical core
    process_learning_process_per_physical_core = True
    # Loading hasn't been very helpful
    process_learning_init_at_previous_results = False
    predicate_invent_neural_symbolic_predicates = False
    predicate_invent_invent_derived_predicates = False
    cluster_learning_one_effect_per_process = False
    use_derived_predicate_in_heuristic = True
    process_planning_heuristic_weight = 1.0
    build_exogenous_process_index_for_planning = True
    process_planning_use_abstract_policy = False
    process_planning_max_policy_guided_rollout = 10
    process_planning_set_parameters_one = False
    # On an execution-time option failure (e.g. a fresh BiRRT collision caused
    # by drift between the refinement simulator and the real environment),
    # re-refine from the current state and retry, up to this many times. 0
    # disables replanning (the option failure is terminal, as before).
    process_planning_max_execution_replans = 0
    # Whether non-oracle planning approaches augment with the ground-truth
    # helper types, predicates, and objects (e.g. the domino/fan grid). Shared
    # by both the process-planning family (process/param learning, predicate
    # invention, ExoPredicator, ...) and the agent-planning family; the oracle
    # always does regardless, the others opt in via this flag.
    use_gt_helpers = False
    process_task_planning_heuristic = 'h_ff'
    wait_option_terminate_on_atom_change = True
    running_no_invent_baseline = False

    # torch GPU usage setting
    use_torch_gpu = False

    # torch model parameters
    learning_rate = 1e-3
    weight_decay = 0
    mlp_regressor_max_itr = 10000
    mlp_regressor_hid_sizes = [32, 32]
    mlp_regressor_clip_gradients = False
    mlp_regressor_gradient_clip_value = 5
    mlp_classifier_hid_sizes = [32, 32]
    mlp_classifier_balance_data = True
    cnn_regressor_max_itr = 500
    cnn_regressor_conv_channel_nums = [3, 3]
    cnn_regressor_conv_kernel_sizes = [5, 3]
    cnn_regressor_linear_hid_sizes = [32, 8]
    cnn_regressor_clip_gradients = True
    cnn_regressor_gradient_clip_value = 5
    neural_gaus_regressor_hid_sizes = [32, 32]
    neural_gaus_regressor_max_itr = 1000
    mlp_classifier_n_iter_no_change = 5000
    implicit_mlp_regressor_max_itr = 10000
    implicit_mlp_regressor_num_negative_data_per_input = 5
    implicit_mlp_regressor_num_samples_per_inference = 100
    implicit_mlp_regressor_temperature = 1.0
    implicit_mlp_regressor_inference_method = "derivative_free"
    implicit_mlp_regressor_derivative_free_num_iters = 3
    implicit_mlp_regressor_derivative_free_sigma_init = 0.33
    implicit_mlp_regressor_derivative_free_shrink_scale = 0.5
    implicit_mlp_regressor_grid_num_ticks_per_dim = 100

    # ml training parameters
    pytorch_train_print_every = 1000

    # sampler learning parameters
    sampler_learner = "neural"  # "neural" or "random" or "oracle"
    max_rejection_sampling_tries = 100
    sampler_mlp_classifier_max_itr = 10000
    sampler_mlp_classifier_n_reinitialize_tries = 1
    sampler_learning_use_goals = False
    sampler_disable_classifier = False
    sampler_learning_regressor_model = "neural_gaussian"
    sampler_learning_max_negative_data = 100000

    # option learning parameters
    option_learning_action_converter = "identity"

    # interactive learning parameters
    interactive_num_ensemble_members = 10
    interactive_query_policy = "threshold"
    interactive_score_function = "entropy"
    interactive_score_threshold = 0.05
    interactive_random_query_prob = 0.5  # for query policy random
    interactive_num_requests_per_cycle = 10
    predicate_classifier_model = "mlp"  # "mlp" or "knn"
    predicate_mlp_classifier_max_itr = 100000
    predicate_mlp_classifier_n_reinitialize_tries = 1
    predicate_mlp_classifier_init = "default"  # or "normal"
    predicate_knn_classifier_n_neighbors = 1

    # online NSRT learning parameters
    online_nsrt_learning_requests_per_cycle = 10
    online_learning_max_novelty_count = 0
    online_nsrt_learning_number_of_tasks_to_try = 1
    online_nsrt_learning_requests_per_task = 3
    online_learning_assert_no_exclude_pred = True

    # active sampler learning parameters
    active_sampler_learning_model = "myopic_classifier_mlp"
    active_sampler_learning_feature_selection = "all"
    active_sampler_learning_knn_neighbors = 3
    active_sampler_learning_use_teacher = True
    active_sampler_learning_num_samples = 100
    active_sampler_learning_score_gamma = 0.5
    active_sampler_learning_fitted_q_iters = 5
    active_sampler_learning_explore_pursue_goal_interval = 5
    active_sampler_learning_object_specific_samplers = False
    # shared with maple q function learning
    active_sampler_learning_n_iter_no_change = 5000
    active_sampler_learning_num_lookahead_samples = 5
    active_sampler_learning_explore_length_base = 2
    active_sampler_learning_num_ensemble_members = 10
    active_sampler_learning_exploration_sample_strategy = "epsilon_greedy"
    active_sampler_learning_exploration_epsilon = 0.5
    active_sampler_learning_replay_buffer_size = 1000000
    active_sampler_learning_batch_size = 64

    # maple q function parameters
    use_epsilon_annealing = True
    min_epsilon = 0.05
    maple_q_same_hla_option_param_space = True

    # skill competence model parameters
    skill_competence_model = "optimistic"
    skill_competence_model_num_em_iters = 3
    skill_competence_model_max_train_iters = 1000
    skill_competence_model_learning_rate = 1e-2
    skill_competence_model_lookahead = 1
    skill_competence_model_optimistic_window_size = 5
    skill_competence_model_optimistic_recency_size = 5
    skill_competence_default_alpha_beta = (10.0, 1.0)
    skill_competence_initial_prediction_bonus = 0.5

    # refinement cost estimation parameters
    refinement_estimator = "oracle"  # default refinement cost estimator
    refinement_estimation_num_skeletons_generated = 8

    # refinement data collection parameters
    refinement_data_num_skeletons = 8
    refinement_data_skeleton_generator_timeout = 20
    refinement_data_low_level_search_timeout = 5  # timeout for refinement try
    refinement_data_failed_refinement_penalty = 5  # added time on failure
    refinement_data_include_execution_cost = True
    refinement_data_low_level_execution_cost = 0.05  # per action cost to add

    # CNN refinement cost estimator image pre-processing parameters
    cnn_refinement_estimator_crop = False  # True
    cnn_refinement_estimator_crop_bounds = (320, 400, 100, 650)
    cnn_refinement_estimator_downsample = 2

    # Span counts for train/test task distributions; the body pool is their max.
    bridge_train_span_blocks = 3
    bridge_test_span_blocks = 3
    # Four-span repairs, opt-in: a cohort that sets them is not
    # comparable with earlier Bridge cohorts.
    # Place lifts straight up at the pick's xy before the transit at
    # transport height, so a carried row clears the standing legs
    # instead of sweeping across them from the pick height.
    bridge_lift_before_transit = False
    # Certify a candidate bridge only once every robot link is at least
    # this far from every block (0 = certify at the release step), so
    # the settle check never runs against a gripper still on the row.
    bridge_goal_robot_clearance = 0.0
    # Physics substeps a candidate bridge settles for before the
    # certificate judges its geometry (60 is three actions' worth,
    # 0.25 s). A welded row released with one end pressed onto a leg
    # rebounds for longer than that: a bridge whose goal held from
    # 0.33 s to the end of its 10 s recording was judged at 0.25 s, in
    # the rebound, and scored as lost (2026-11-11). 240 gives it one
    # second. A finished bridge keeps creeping in idle play, so the
    # settle is a fixed time and never a wait for rest.
    bridge_goal_settle_substeps = 60
    # Test level only: the two legs already stand on the site pads.
    bridge_test_legs_at_sites = False
    # Test level only: a cabinet hangs over one site, drawn per task, and
    # the gap between the sites, so that at the seat the hand has room only
    # over the block at the other end of the row. Training keeps the open
    # table.
    bridge_test_cabinet = False
    # A glued row that is dropped breaks at every joint, on training and test
    # levels; on a test level that also loses the level.
    bridge_drop_breaks = False
    # Whether such a drop is measured from the height at which the hand
    # let the row go. Off, it is measured from the row's highest point
    # since then, so a row that springs up as the hand opens (a row that
    # sagged in the grasp does) counts as dropped from the top of that
    # spring.
    bridge_drop_from_release = False
    # The name agents see for the glue bottle and for its type: "glue" when
    # on, "bottle" when off. Off keeps the name that older runs and their
    # saved recordings use. A camera agent gets no feature that says what
    # the object holds, so the name is the only place that can say it.
    bridge_bottle_named_glue = False
    # Whether the yellow patch of a face shows before the face is fully
    # wet: fainter for a smaller glue value, and gone again when the value
    # returns to zero. Off, only a fully wet face shows a patch, so a camera
    # sees nothing of a value that a state feature shows.
    bridge_glue_patch_fades_in = False

    # Balance2 (the bridge scene with one narrow fixed leg): span counts
    # for the train/test task distributions; the body pool is their max.
    balance2_train_span_blocks = 2
    balance2_test_span_blocks = 4
    # Density of material 1 over the density of material 0. A block's
    # mass is its density times its length.
    balance2_density_ratio = 3.0
    # Width of the fixed leg along the beam, in metres.
    balance2_leg_width = 0.02
    # Each span block's length is drawn from this range, in metres.
    balance2_span_length_range = (0.06, 0.14)
    # Certify a candidate balance only once every robot link is at least
    # this far from every block, and after this many physics substeps of
    # free settling (480 is two seconds).
    balance2_goal_robot_clearance = 0.01
    balance2_goal_settle_substeps = 480
    # A balance counts once it has held for this many steps in a row with
    # the robot clear. A beam that tips within the dwell falls while the
    # episode still runs, so the level's fall rule applies to it.
    balance2_goal_dwell_steps = 24
    # Rolling friction of the gripper's finger pads. The span blocks have
    # none, so that a beam on the leg is free to tip; the pads carry it so
    # that a block does not roll in the grasp.
    balance2_finger_rolling_friction = 0.01
    # Whether the test goal fixes the order of the span blocks along the
    # beam, with the block of the single material at one end of the row.
    # Off: any order wins.
    balance2_test_fixed_order = False

    # bridge policy parameters
    bridge_policy = "learned_ldl"  # default bridge policy

    # glib explorer parameters
    glib_min_goal_size = 1
    glib_max_goal_size = 1
    glib_num_babbles = 10

    # greedy lookahead explorer parameters
    greedy_lookahead_max_num_trajectories = 100
    greedy_lookahead_max_traj_length = 2
    greedy_lookahead_max_num_resamples = 10

    # active sampler explorer parameters
    active_sampler_explore_use_ucb_bonus = True
    active_sampler_explore_bonus = 1e-1
    active_sampler_explore_task_strategy = "planning_progress"
    active_sampler_explorer_replan_frequency = 100
    active_sampler_explorer_planning_progress_max_tasks = 10
    active_sampler_explorer_planning_progress_max_replan_tasks = 5
    active_sampler_explorer_skip_perfect = True
    active_sampler_learning_init_cycles_to_pursue_goal = 1

    bilevel_planning_explorer_enumerate_plans = False

    exploit_bilevel_planning_explorer_fallback_explorer = "RandomOptions"

    # grammar search invention parameters
    grammar_search_grammar_use_single_feature = True
    grammar_search_grammar_includes_givens = True
    grammar_search_grammar_includes_negation = True
    grammar_search_grammar_includes_foralls = True
    grammar_search_grammar_use_diff_features = False
    grammar_search_grammar_use_euclidean_dist = False
    grammar_search_grammar_use_skip_grammar = True
    grammar_search_use_handcoded_debug_grammar = False
    grammar_search_forall_penalty = 1
    grammar_search_pred_selection_approach = "score_optimization"
    grammar_search_pred_clusterer = "oracle"
    grammar_search_true_pos_weight = 10
    grammar_search_false_pos_weight = 1
    grammar_search_bf_weight = 1
    grammar_search_operator_complexity_weight = 0.0
    grammar_search_pred_complexity_weight = 1e-4
    grammar_search_max_predicates = 200
    grammar_search_predicate_cost_upper_bound = 6
    grammar_search_prune_redundant_preds = True
    grammar_search_score_function = "expected_nodes_created"
    grammar_search_additional_bonus_for_matching_plan = 0
    grammar_search_heuristic_based_weight = 10.
    grammar_search_max_demos = float("inf")
    grammar_search_max_nondemos = 50
    grammar_search_energy_based_temperature = 10.
    grammar_search_task_planning_timeout = 1.0
    grammar_search_search_algorithm = "hill_climbing"  # hill_climbing or gbfs
    grammar_search_hill_climbing_depth = 0
    grammar_search_parallelize_hill_climbing = False
    grammar_search_gbfs_num_evals = 1000
    grammar_search_off_demo_count_penalty = 1.0
    grammar_search_on_demo_count_penalty = 10.0
    grammar_search_suspicious_state_penalty = 10.0
    grammar_search_expected_nodes_upper_bound = 1e5
    grammar_search_expected_nodes_optimal_demo_prob = 1 - 1e-5
    grammar_search_expected_nodes_backtracking_cost = 1e3
    grammar_search_expected_nodes_allow_waits = True
    grammar_search_classifier_pretty_str_names = ["?x", "?y", "?z", "?w"]
    grammar_search_vlm_atom_proposal_prompt_type = \
        "options_labels_whole_traj_diverse"
    grammar_search_vlm_atom_label_prompt_type = "per_scene_naive"
    grammar_search_vlm_atom_proposal_use_debug = False
    grammar_search_parallelize_vlm_labeling = True
    grammar_search_select_all_debug = False
    grammar_search_invent_geo_predicates_only = False
    grammar_search_early_termination_heuristic_thresh = 0.0
    grammar_search_recognizing_unsolvable_goals_bonus = 1000

    # grammar search clustering algorithm parameters
    grammar_search_clustering_gmm_num_components = 10

    # filepath to be used if offline_data_method is set to
    # demo+labelled_atoms
    handmade_demo_filename = ""
    # filepath to be used if offline_data_method is set to
    # saved_vlm_img_demos_folder
    vlm_trajs_folder_name = ""
    vlm_predicate_vision_api_generate_ground_atoms = False
    # At test-time, we will use the below number of states
    # as part of labelling the current state's VLM atoms.
    vlm_test_time_atom_label_prompt_type = "per_scene_naive"
    # Whether or not to save eval trajectories
    save_eval_trajs = True
    rgb_observation = False
    render_init_state = False
    use_counterfactual_dataset_path_name = False
    use_classification_problem_setting = False
    classification_has_counterfactual_support = True

    # dino similarity approach
    dino_model_name = "dinov2_vits14"
    distance_function = "dtw"

    # vlm predicate invention parameters
    vlm_predicator_oracle_base_predicates = False
    vlm_predicator_oracle_learned_predicates = False
    vlm_predicator_use_grammar = True
    vlm_predicator_num_proposal_batches = 1

    # agent SDK online abstraction learning parameters
    agent_sdk_model_name = "claude-opus-5"
    agent_sdk_max_agent_turns_per_iteration = 50
    # Consecutive agent queries that die without the agent doing ANY work
    # (an auth/billing banner as the only assistant text, an error result,
    # or a stream error before the first tool call) before the run
    # terminates with AgentSessionFatalError. Such failures make every
    # future query hopeless, but each one returns in ~1 s at $0.00 and is
    # otherwise indistinguishable from an attempt that produced nothing,
    # so without this check the solve restart / replan / online-cycle
    # budgets grind
    # through hundreds of instant failures (run_20260721_161159: 300
    # "organization has disabled Claude subscription access" queries
    # across 10 cycles, agent never ran). 0 disables the check.
    agent_sdk_max_consecutive_fatal_queries = 3
    # Reasoning effort for the agent SDK's Claude agent. One of "low",
    # "medium", "high", "max" to set it, or "" / "default" to leave it unset
    # (the model's own default). With adaptive thinking this is the control
    # for how much the agent deliberates per response.
    agent_sdk_reasoning_effort = ""
    agent_sdk_agent_timeout = 300  # seconds per iteration
    # Longest side (px) of scene images rendered for the agent (saved to the
    # sandbox and, rarely, returned inline). Every image the agent Reads
    # stays in its conversation for the rest of the session, and vision
    # tokens scale with pixel count (~(w*h)/750), so 900px renders cost
    # ~1100 tokens per view vs ~350 at 512px. Agent-facing renders scope
    # pybullet_camera_width/height down to this cap at generation time
    # (see agent_render_resolution), which also makes the render itself
    # cheaper; 0 disables the cap. Videos are unaffected.
    agent_sdk_image_max_px = 512
    # Max size (bytes) of a single newline-delimited JSON message the agent SDK
    # subprocess transport will buffer. The SDK default is 1 MB, which a tool
    # result embedding a base64 scene image (e.g. a sim.render() at
    # 900x900) can exceed -> "JSON message exceeded
    # maximum buffer size". 20 MB comfortably fits full-res scene images.
    agent_sdk_max_buffer_size = 20 * 1024 * 1024

    # Sandbox settings for agent SDK
    # sandbox dir with built-in tools
    agent_sdk_use_local_sandbox = False

    # Agent planner approach settings
    # Whether the planner is given a simulator to test candidate plans with
    # (option-model rollouts). When False, the
    # agent must plan open-loop from trajectory data and LLM reasoning alone
    # -- the genuinely model-free baseline.
    agent_planner_use_simulator = True

    # Agent bilevel approach settings
    agent_bilevel_max_samples_per_step = 50  # param samples per step
    # Total options one policy rollout of sim.run_policy may issue: the
    # anti-oscillation bound that converts a retry loop that never
    # progresses into a bounded, attributable failure.
    agent_policy_max_options = 50
    # Consecutive identical failures (same option, objects, and params)
    # after which a sim.run_policy rollout ends with a fatal stuck-loop
    # error. An unchanged command that
    # just failed fails the same way; re-issuing it is a policy bug, not
    # recovery (the 2026-08-22 policy-arm tests burned 20+ of their 50
    # options on one identical colliding PickBlock). 3 still allows a
    # couple of deliberate retries against stochastic motion planning.
    agent_policy_max_repeated_failures = 3
    # The no-effect twin of the guard above: consecutive re-issues of one
    # identical command that keeps COMPLETING with no observable state
    # change (e.g. a MoveTo to the pose the robot already holds). The
    # 2026-08-26 policy-arm cycle-6 test livelocked this way, spinning
    # 10+ of its 50 options on one completed MoveTo the failure guard
    # cannot see (nothing fails). 3 tolerates a benign settle-in-place
    # step without letting a livelock burn the budget.
    agent_policy_max_repeated_noops = 3
    # --auto_resume only resumes from checkpoints modified within this
    # many hours. The checkpoint path ignores the run timestamp, so a
    # RELAUNCH of a finished experiment under the same experiment_id
    # would otherwise silently continue the old run; a Slurm requeue or
    # a prompt resubmission of a live run is always recent.
    auto_resume_max_age_hours = 36.0
    # Per-call wall-clock limit for run_python calls, in seconds (0
    # disables). Enforced cooperatively at every probe sim
    # call, plus a hard async-exception watchdog for sim-free code (a
    # pure-Python loop blocks the event loop, so nothing else can stop
    # it), so a combinatorial sweep stops with its printed output
    # returned (partial results + a cost lesson) instead of blocking the
    # session for hours. Synthesis sessions (candidate-simulator probes,
    # whose rollouts are far slower and whose reset can trigger a
    # refit) are exempt from THIS cap and get the generous one below.
    agent_sdk_python_call_timeout = 600.0
    # Standalone hard cap on one synthesis-session run_python call.
    # Sized for legitimate slow work (candidate-sim rollouts, refits)
    # while still killing runaway in-call sweeps: run_20260826_151728's
    # cycle-1 learn spent 2+ hours inside ONE uncapped ~670-point grid
    # sweep, silent in the logs, headed for the job's wall. The watchdog
    # returns the call's printed output so partial sweep results
    # survive. 0 disables.
    agent_sdk_synthesis_python_call_timeout = 1800.0
    # Wall-clock cap for one canonical ``sim.fit()``. The fit owns its
    # budget: the enclosing run_python call's cap is paused for its
    # duration (see agent_sdk.tools.budget.suspend_budget_watchdog), so
    # a long rollout system-ID fit is never stopped mid-way by the
    # per-call limit. Probes never fit implicitly: after an edit they run
    # the candidate at the last fit's values (declared init values for
    # new params) and report UNFITTED until the agent fits the current
    # file. 0 disables the cap.
    agent_sdk_fit_call_timeout = 3600.0
    # Number of grid points the sim.run physics sweep spreads evenly
    # across the +-1-sigma range of the last applied fit, endpoints
    # included (without the joint belief; with it the sweep reads the
    # belief's interval ends). Endpoints alone (2) are provably
    # insufficient: near a feasibility boundary success is a SPECKLED
    # function of the params, and run_20260724_140531's plan passed both
    # +-1-sigma endpoints (lateral_friction 0.4295/0.5246) while failing
    # deterministically at the true 0.5 between them. Replaying that
    # plan mapped the speckle: a hazard band [~0.494, 0.511] holding
    # ~30% failures at ~0.001 grain, so ANY even grid is a
    # probabilistic detector - a 16-point grid's two in-band points
    # both passed, while the 32-point grid's 0.5046 fails. Per-point
    # rollouts are deterministic measurements costing one rollout
    # (~seconds), so density is cheap sensitivity; designs with real
    # margin pass every density identically.
    agent_plan_validation_physics_margin_points = 32
    # Fork-parallel rollouts: the belief probe's trials/physics_sweep
    # modes and the rollout-sysID objective (each candidate theta scores
    # N trajectory segments) all run N
    # INDEPENDENT fresh-env rollouts; with a value W > 1, up to W run
    # concurrently as forked children (see
    # agent_sdk/parallel_rollouts.py). Verdict/fit semantics are
    # unchanged: each rollout runs under the exact seed / override
    # scope it would run under sequentially, and a failed child is
    # transparently re-run in-process. Benchmark (job 21336169, 8-CPU
    # node, fresh bridge env per rollout): 1.89x at W=2, 3.74x at W=4,
    # 4.81x at W=8. 0 (the default) keeps every rollout sequential;
    # enable in experiment configs sized to the job's CPU allocation
    # (e.g. 6 with --cpus-per-task=8).
    agent_validation_parallel_workers = 0
    # Active-experiment-design exploration: build the learned model's
    # parameter ensemble so the agent can rank candidate probes by the
    # ensemble's disagreement on a step's subgoal atoms
    # (sim.suggest_probes). The agent decides what to run; the harness
    # never moves its parameters. Off => no ensemble is built.
    agent_explorer_info_seeking = False
    # Adaptive info-seeking: with this on (and agent_explorer_info_seeking
    # on), the proactive half of info-seeking - the probe-ranking
    # sim.suggest_probes result and the disagreement guidance - stays
    # dormant until the sim.run physics sweep finds a plan whose success
    # straddles the belief interval (ctx.param_sensitive_refusal_pending);
    # only then does the agent start spending real steps to reduce that
    # uncertainty. This removes the info-seeking step tax on easy levels
    # while keeping the robustness on levels where a fragile plan is
    # found. Off => info-seeking is always active (the original
    # behaviour).
    agent_explorer_info_seeking_adaptive = False
    # Noise-aware probe value (docs/uncertainty/design.md, section
    # 3.5): under a declared observation-noise channel the ensemble
    # disagreement that ranks probes (sim.suggest_probes, the
    # info-seeking sampler, the explorer's disagreement summary) is the
    # mutual information between the ensemble member and the atom's
    # truth as READ from a noisy observation. Each member's predicted
    # state is jittered by the declared sigmas; members whose
    # predictions differ by less than sigma all read the atom as a coin
    # flip and the score goes to 0, because one noisy observation
    # cannot tell them apart and the probe is not worth real steps.
    # Exact channel, undeclared channel or flag off: the plain Bernoulli
    # entropy of the members' truth split (the original score).
    agent_explorer_info_seeking_noise_aware = False
    # Ensemble size used to estimate disagreement. 1 disables scoring
    # (every candidate scores 0) and reduces to first-feasible.
    agent_explorer_info_ensemble_size = 6
    # Per-parameter jitter as a fraction of the ParamSpec box width, for
    # the uniform-fallback ensemble only. The ensemble is a Laplace draw
    # from the fit's LM Jacobian when the fit provides one; uniform jitter
    # is for when it does not (e.g. oracle params, where no fit runs).
    agent_explorer_info_perturb_frac = 0.15

    # Per-step observed feature delta that counts as "still moving"
    # (meters / radians; settled dominoes jitter ~1e-5, a toppling one
    # moves ~1e-2/step).
    code_sim_learning_rollout_settle_tol = 1e-3
    # Steps kept after the last observed motion, so the rollout is still
    # scored on coming to rest at the right pose.
    code_sim_learning_rollout_settle_margin = 20
    # Candidates per physical parameter for the coarse grid sweep that
    # seeds the rollout LM start (0 disables). Needed because the
    # rollout SSE can be locally flat at the declared init (domino
    # topple reach saturates above friction ~0.5), stalling LM's finite
    # differences even on informative data; the sweep costs
    # num_points+1 rollout evals per physical param.
    code_sim_learning_rollout_grid_seed_points = 7
    # Coordinate-sweep passes for the grid seeding. One pass sweeps each
    # physical param in declaration order with the others held fixed, so
    # a param swept early is stuck with its neighbors' pre-sweep values;
    # later passes re-sweep in the updated context, and the loop stops
    # early once a full pass moves nothing. Deterministic rollouts are
    # memoized within one seeding call, so a converged extra pass costs
    # no new rollouts; 3 passes (vs 2) buys a final sweep whose pools
    # were all evaluated in the settled context whenever pass 2 still
    # moved something.
    code_sim_learning_rollout_grid_sweep_passes = 3
    # Relative SSE tolerance defining the sweep's "data-equivalent" flat
    # set: candidates whose SSE is within max(same-theta noise floor,
    # frac * best SSE) of the best candidate are indistinguishable on
    # this data, and the value chosen among them is the one nearest the
    # anchor (the prior belief) in fit space. This keeps a compensating
    # param at its anchor instead of chasing insignificant SSE gains
    # (run_20260711_224624: spinning_friction was dragged 0.5 -> 0.024,
    # true 0.5, for a 1.6% SSE gain after lateral_friction over-moved),
    # and resolves a saturated landscape to its anchor-side edge instead
    # of an arbitrary interior grid point. 0 disables the flat set (the
    # raw per-candidate argmin wins, the legacy behavior).
    code_sim_learning_rollout_grid_flat_frac = 0.05
    # Interval-first parameter belief (docs/uncertainty/design.md,
    # section 3.7): the planner's belief about a physical parameter is
    # the fit's posterior - the most likely value with its +-1 sigma
    # interval - for every parameter the data moved off its anchor, not
    # only for the ones whose posterior contracted below a fixed
    # fraction of the prior. A parameter that moved but whose posterior
    # stayed wide gets the dedicated verdict "wide posterior"
    # (Verdict.WIDE): its most likely value is deployed, and
    # sim.run(physics_sweep=True) certifies plans across its whole
    # interval. A mixed sweep (some
    # points pass, some fail) is reported as the interval straddling the
    # plan's success boundary, with the passing and failing ranges, and
    # arms adaptive info-seeking (the probe trigger). The fit report
    # states each interval in words with the anchor's position relative
    # to it. The grid sweep's data-equivalence tolerance then measures
    # the model-bias part of the SSE only: the declared noise channel's
    # expected SSE is subtracted first (see expected_noise_sse) and a
    # likelihood-ratio floor of flat_sigmas^2 * noise_sigma^2 applies,
    # so a wider posterior under noise reads as the honest answer rather
    # than as failure. Motivated by the sigma sweep (section 8): at 1 cm
    # domino noise the friction posterior 0.40 [0.22, 0.72] did not
    # contract below 0.7 of the prior, so the verdict switch discarded
    # it for the 0.1 anchor (outside the interval) and never swept.
    # Off keeps the verdict switch (ablation).
    code_sim_learning_interval_belief = False
    # Likelihood-ratio floor of the grid sweep's flat tolerance under
    # the interval belief, in posterior sigmas: candidates whose SSE
    # differ by less than flat_sigmas^2 * noise_sigma^2 are
    # data-equivalent at that confidence (delta chi-square = k^2 for
    # one parameter under the objective's own Gaussian). Only used with
    # code_sim_learning_interval_belief.
    code_sim_learning_rollout_flat_sigmas = 1.0
    # Bisection evaluations per moved param that refine the anchor-side
    # edge of its flat set to sub-grid resolution (0 disables). The
    # 7-point log grid has ~2.4x spacing, so a true value mid-gap is
    # unrepresentable: on run_20260711_224624 true lateral friction 0.5
    # sat between candidates 0.342 and 0.827 and the fit reported the
    # 0.827 grid point (+65%) every cycle, LM being unable to descend
    # a chaotic replay landscape from a coarse seed.
    code_sim_learning_rollout_grid_refine_evals = 4
    # Floor (in FIT space, so ~fractional for log-scale params) on the
    # posterior width the identifiability report assigns to a
    # rollout-fit parameter. Two systematic errors make a raw landscape
    # width dishonest at the low end: (1) the flat-edge bisection can
    # collapse the flat set to a single point (each midpoint lowers the
    # best SSE, shrinking the relative flat tolerance until only the
    # newest point survives), which reads as posterior_std = 0 -
    # certainty the sweep's finite evaluations cannot support; (2) the
    # free-running replay objective carries model bias that no local
    # landscape statistic can see (measured fits land 1-40% off truth
    # on clean data: lateral_friction 0.5319 vs 0.5 on
    # run_20260723_091108, 0.1414 vs 0.1 on run_20260708_213258). The
    # default 0.1 (~+-10% for log params) brackets the typical bias;
    # the consumers of the reported width (verdict contraction, the
    # physics sweep's sigma points) inherit the floor.
    # 0 disables.
    code_sim_learning_rollout_min_posterior_width = 0.1
    # The fit's Gaussian prior on each parameter is at least as wide as
    # the parameter's declared range (fit space), instead of 0.75x its
    # starting value. That prior width suits starting values that are
    # calibrated defaults (a supplied domain base); for an arm whose
    # starting values are the agent's guesses (EMPIRIC from assets), a
    # parameter the recordings do not constrain must keep a posterior as
    # wide as its range, or the belief claims a knowledge it lacks
    # (2026-10-04: a spinning friction started at 0.05 came out
    # 0.057-0.12 with the world at 0.5).
    # Guesses earn no deference beyond that prior either: the grid's flat
    # band drops its relative term (SysIdConfig.flat_band_frac), so
    # data-equivalence is the likelihood floor the belief scores with,
    # and the anchor ablation does not run. With the band, a spinning
    # friction whose best candidate (0.67, world 0.5) beat the guessed
    # 0.005 by 2.8 nats stayed at 0.005, outside the belief's own 68%
    # interval of 0.39 to 0.71 (2026-10-09).
    code_sim_learning_prior_spans_bounds = False
    # With guessed starting values (code_sim_learning_prior_spans_bounds)
    # the fit also searches the whole box: a scrambled Sobol design of
    # this many points (fit space) is scored in one batch, and the
    # rollout LM runs from the best global_starts of them beside the fit
    # from the guesses. The best result by posterior cost is the point
    # estimate, and every result within the model's own misfit of it is
    # a basin of the parameter belief. A sweep that moves one parameter
    # at a time from the guesses can settle in a compensating basin: seed
    # 1 of the Domino round fixes_r4 fit spinning friction 0.01 (mass
    # 0.6, restitution 0.43) while the world's materials (spinning
    # friction 0.5) scored better on the same recording. 0 disables.
    code_sim_learning_rollout_global_design_points = 128
    code_sim_learning_rollout_global_starts = 3
    # Goodness-of-fit trimming threshold for rollout sysID, as a
    # multiple of the fit's noise_sigma (0 disables): a segment whose
    # best-achievable RMS over the candidate param grid exceeds
    # factor*noise_sigma is unexplainable at ANY params (chaotic
    # recording / model misfit), so it is dropped before fitting.
    # With normalized residuals the clean vs chaotic clusters sit at
    # <=0.012 vs >=0.074 dimensionless RMS on domino replay data
    # (run_20260711_141026): factor 2.0 (threshold 0.10) separates
    # them, while 3.0 (0.15) admits robot-scraping segments that drag
    # the friction fit 40% low on sparse early-cycle data (measured:
    # cycle-1 replay fits 0.0564 at 3.0 vs 0.0988 at 2.0, true 0.1).
    code_sim_learning_rollout_trim_rms_factor = 2.0
    # Consistency requirement among surviving trajectories (0 disables):
    # at the joint fit, each survivor's RMS must be within this factor
    # of its own best-achievable RMS. A survivor fitting much worse than
    # it could means the set disagrees on the params (a recording can be
    # accidentally explainable at WRONG params and outvote clean data);
    # the survivor with the largest best-RMS is dropped and the fit
    # reruns, anchoring on the cleanest data.
    code_sim_learning_rollout_consistency_factor = 3.0
    # Huber cap on each (scaled) rollout residual: residuals beyond
    # this many scale units contribute linearly instead of
    # quadratically to the SSE/LM objective (0 disables). Rationale:
    # per-step residuals through contact are chaotic in theta - a
    # replay can diverge QUALITATIVELY at one grid candidate and not
    # its neighbors (measured 2026-07-25 on a recorded single-domino
    # topple at true friction 0.5: SSE 248.7 at theta 0.4746 vs 0.0025
    # at 0.4743, the spike being a diverged replay that slid 0.22 m vs
    # the recorded 0.09 m) - and one such spike can steer the grid fit
    # to a wrong basin. Capping bounds a diverged replay's vote while
    # still penalizing it. Value in dimensionless scale units (typical
    # motion ~1: each residual is divided by its feature's observed
    # motion span, and angular residuals are wrapped and divided by pi).
    code_sim_learning_rollout_huber_delta = 1.0
    # Extra weight on the per-trajectory SUMMARY residuals appended to
    # the per-step objective (0 disables): the settled endpoint
    # features and the per-object motion-onset step. These are the
    # smooth-in-theta observables (an ABC-style summary-statistic
    # objective): slide distances and rest poses respond monotonically
    # to friction while mid-flight paths are chaos. Offline A/B on
    # run_20260724_232411's re-executed explore episodes: the summary
    # objective separates the true friction from the neighboring grid
    # point by ~21x where per-step SSE manages ~1.25x. Each summary
    # residual enters the SSE with this factor squared.
    code_sim_learning_rollout_summary_weight = 5.0
    # --- scoring against an external observation track (Step 3) --------------
    # Score the free-running rollout against a markerless per-frame pose track
    # instead of against every recorded state. Under open-loop execution the
    # recorded states are the TWIN's own simulation -- correcting nothing --
    # so a per-step SSE over them recovers the twin's friction by
    # construction. The track is the only real evidence in the episode.
    code_sim_learning_rollout_score_observed_only = False
    # The track to score against: the trajectory JSON the markerless pipeline
    # emits. Empty means none available, which is a fallback-and-warn rather
    # than a silent zero (see the flag above).
    code_sim_learning_rollout_track_path = ""
    # Restrict the scored feature scope to these object types; empty keeps
    # every type, which is what the global-fidelity report wants. ["domino"]
    # for the friction experiment: the arm is commanded, so it reproduces at
    # every friction and can only dilute -- and with it in scope the episode
    # never rests, so rest-point segmentation can never cut.
    code_sim_learning_rollout_scope_types: List[str] = []
    # Features that cannot carry physics signal, dropped from the scored scope
    # when scope_types is set. A colour channel does not move; a settle
    # tolerance is not meaningful applied to a boolean.
    code_sim_learning_rollout_nonkinematic_features: List[str] = [
        "r", "g", "b", "is_held"
    ]
    # A fall is believed only once it rises this far above a domino's own
    # first reading, and holds for onset_min_persist samples. Far above both
    # measured spurious effects: gripper occlusion produced 29 deg and
    # orientation drift 13 deg, so neither can manufacture a topple.
    code_sim_learning_onset_confirm_deg = 45.0
    # Having confirmed, the onset is backdated to where the angle last sat
    # within this much of the domino's baseline.
    code_sim_learning_onset_deg = 5.0
    # Consecutive samples required at or past the confirmation angle. Mirrors
    # cascade_certificate._TOPPLE_MIN_STEPS: one sample carries no
    # information.
    code_sim_learning_onset_min_persist = 3
    # Object-name prefix mapped onto the track's integer domino ids.
    code_sim_learning_track_object_prefix = "domino_"
    # Rigid transform taking the track's frame into the env's world frame,
    # applied to the track's positions before they are matched to objects.
    # The markerless pipeline emits poses in the ROBOT BASE frame while a
    # twin state is in the env's own world frame, and for the domino env
    # those differ by a quarter turn (see
    # pybullet_domino.real_geometry.base_to_world_transform). Matching is
    # invariant to a translation -- it votes over candidate offsets, which is
    # what absorbs the camera calibration error -- but NOT to a rotation, so
    # without this every pair sits hundreds of mm apart and nothing matches.
    # Identity by default: an env whose track is already in world frame, and
    # every test that builds both sides in one frame, must be untouched.
    code_sim_learning_track_frame_yaw = 0.0
    code_sim_learning_track_frame_xy = (0.0, 0.0)
    # Frames per second assumed when a track carries no per-frame timestamps.
    code_sim_learning_track_fallback_fps = 60.0
    # How long a fit waits for the tracks its manifest promised. The online
    # loop fits as soon as an episode ends, while post-processing is still
    # running -- about 3x the length of the take. Not waiting means falling
    # back to per-step scoring, which under open-loop scores the twin against
    # itself, so the wait is what keeps the flag meaning what it says. This is
    # the LEARNER waiting for its data, which is fine; open-loop exists to
    # stop the ROBOT waiting. 0 disables.
    code_sim_learning_track_wait_s = 900.0
    # Floor for the per-feature motion span used in residual
    # normalization, so a feature that never moves in the fit data does
    # not blow up its (noise) residuals. Units: the feature's own
    # (meters / radians / ...).
    code_sim_learning_rollout_feature_scale_floor = 0.05
    # Consecutive settled steps (per settle_tol) required for a rest
    # point to become a segment boundary.
    code_sim_learning_rollout_segment_min_rest_steps = 10
    # The fit-side filter (docs/uncertainty/design.md, section 3.3,
    # the errors-in-variables fallback): under a declared
    # observation-noise channel the settled-tail truncation and the
    # rest-point segmentation detect motion sigma-relatively. A step is
    # active when the mean of the next noise_window frames differs from
    # the mean of the previous noise_window frames by more than
    # settle_sigmas standard errors of that difference
    # (sigma_f * sqrt(2 / window)), floored at settle_tol, instead of
    # the per-step delta, which under a centimetre of noise flags every
    # step (1 cm noise against a 1 mm tolerance) so no rest point is
    # ever found and no tail is ever cut. Each rest-anchored segment
    # then starts from the mean of its preceding rest window: the
    # rollout's initial condition is the denoised rest pose (noise
    # sigma / sqrt(window)) rather than one noisy frame, which is what
    # an initial-condition latent under the declared sigma resolves to
    # while the objects are at rest, without extra fit parameters. Off,
    # or an exact channel, keeps the per-step detector and the observed
    # first frame.
    code_sim_learning_rollout_noise_filter = False
    code_sim_learning_rollout_noise_window = 8
    code_sim_learning_rollout_settle_sigmas = 3.0
    # Advisory, agent-owned structural repair and decision-driven probes.
    # Spend simulator compute on recorded-action validation before more real
    # experiments; default off for controlled continual MB comparisons.
    agent_model_repair = False

    # Pre-fit sensitivity screen: a physical param whose SSE span over
    # its own grid sweep does not exceed factor * the same-theta SSE
    # noise floor is "insensitive" on this data - the rollouts do not
    # respond to it, so its fitted value is noise. It is reported as
    # such and its anchor (env-registry baseline) is kept instead of
    # the fitted value. 0 disables the screen.
    code_sim_learning_rollout_sensitivity_factor = 2.0
    # Pooled-evidence arbitration of a cross-cycle conflict: when the
    # new fit is flagged (see above) but explains the fit's surviving
    # segments with an SSE at least this factor smaller than the
    # held value does, the jump is accepted instead of held - the two
    # fits are nested (the new one saw a superset of the data), so a
    # decisive pooled-objective gap is real evidence, not probe
    # overconfidence (run_20260727_210827 seed1: pooled SSE 0.14 at the
    # new 0.4748 vs ~4.4 at the held 0.9313, yet the hold kept 0.9313
    # for the rest of the run). 0 disables arbitration.
    code_sim_learning_rollout_consistency_sse_ratio = 3.0
    # The Laplace evidence (docs/uncertainty/design.md, section 3.4):
    # every rollout fit with a Jacobian at the MAP reports its log
    # evidence next to its SSE, and the sim.fit report quotes the delta
    # against the previous canonical simulator version when both score
    # the same residual set. A version that adds parameters has to win
    # on evidence, not on residual: the evidence integrates over the
    # parameters, so under noise a rule that only fits the noise lowers
    # it while the SSE falls. Off: no evidence is computed or reported.
    code_sim_learning_fit_evidence = False
    # Whether a fit reuses its replays between parameter points
    # (replay_reuse.py). A point that differs only in declared parameters a
    # replay did not read takes that replay's residuals, and a replay that
    # still has to run takes the engine's answers from an earlier one for as
    # long as it makes the same engine calls (physics_reuse.py). The
    # residuals are the ones a plain replay would give, to the bit, so the
    # fit is the same in less time.
    code_sim_learning_reuse_replays = False

    # Run the local searches from a fit's best starting points side by side, in
    # shared batches of replays, instead of one after another (side_by_side.py;
    # needs code_sim_learning_reuse_replays). The results are the same; it saves
    # time where a fit has more workers than one search keeps busy.
    code_sim_learning_side_by_side_starts = False

    # Start a fit's local search also from the values the last published fit
    # ended at, next to the declared start values, and keep the result that
    # fits better. Values carry over by parameter name, moved into the range
    # now declared; a new parameter keeps its declared start value. The
    # start that fits the recordings better runs first, and the other one
    # only when it would end inside the search's share of the fit's time, so
    # a fit with little time costs two more replays of the recordings. In
    # round es4's Balloons seed 1 a model version that contained the one
    # before it, started from the same declared values, ended at 2.3 times
    # its error and lost the evidence comparison by 2,201; 45 of that run's
    # 87 fits had no time for the whole-box search. Off by default.
    code_sim_learning_start_from_last_fit = False

    # Whether a fit whose search reaches its share of the fit call's time
    # (agent_sdk_fit_call_timeout) stops there and goes on from the best point
    # it has scored (fit_time.py), in place of running past the limit and
    # returning nothing. The report and each rehearsal on that fit say that it
    # is not settled, and it is not kept as the program's fit: the next call
    # searches again. A search that ends in time gives the same fit.
    code_sim_learning_fit_best_at_limit = False

    # Ablations A6+A7 combined ("no uncertainty"): when False, nothing
    # consumes a posterior over the model parameters. The physics-margin sigma
    # points are never built (so the probe's physics_sweep has nothing
    # to sweep) and the rule-parameter ensemble stays empty (so the
    # info-seeking disagreement score has nothing to score). Fits
    # still run; only their point estimates are used.
    agent_sim_learn_param_uncertainty = True
    # Ablation A4 ("no harness parameter fitting"): when True, no
    # harness-side parameter estimation runs - not sim.fit (it refuses),
    # not the deployment-time fit, not the residual report's fit_params /
    # sweep_params. The agent may still estimate values in its own
    # sandbox code and write them into its declarations. Each parameter's
    # declared init_value is its point estimate and its declared
    # [lo, hi] box is its plausible interval: the physics-margin points
    # span the box and the rule-parameter ensemble is drawn uniformly
    # from it, so sampling and perturbed rollouts are untouched and
    # only estimation is removed.
    agent_sim_learn_declared_params_only = False
    # With agent_sim_learn_declared_params_only, for an arm whose agent
    # must not learn that a harness fit exists: the prompts, the tool
    # descriptions, the probe's reports and its refusals say only what
    # the model runs at (its declared values and ranges). They name no
    # harness fit and nothing withheld. The arm's class also gives the
    # agent a probe without the fit entry points
    # (agent_continual_from_assets_declared), and a traceback shown to
    # the agent leaves out the harness's own frames.
    agent_sim_learn_fit_invisible = False
    # With continual_uncertainty_decisions off and the observation noise
    # undeclared, for an arm whose agent must not learn that the harness
    # can represent uncertainty: the prompts, the tool descriptions, the
    # probe's reports and its refusals say what the model runs at (the
    # latest observation and one fitted value per parameter). They name
    # no noise, belief, draw or stress test, and nothing withheld. The
    # arm's class also gives the agent a probe without the calls built on
    # a belief (agent_continual_from_assets_point), and a traceback shown
    # to the agent leaves out the harness's own frames.
    continual_point_values_only = False
    # Program world model arm (agent_program_world_model, paper arm C4 in
    # the form of Pinductor): the belief over the program's hidden state
    # is a particle set of this size (drawn from the program's
    # initial_latent), the score's distance kernel is
    # exp(-distance / bandwidth) with distances in feature-std units,
    # and the score report shows this many worst transitions.
    agent_program_belief_particles = 6
    agent_program_kernel_bandwidth = 0.2
    agent_program_score_max_examples = 3

    # Allowlist of env predicate names surfaced to the agent for
    # agent_sim_learning and its subclasses (e.g.
    # agent_sim_predicate_invention). Empty list defers to the class's
    # KEPT_INITIAL_PREDICATE_NAMES attribute: None for agent_sim_learning
    # (keep every env predicate), {"Holding"} for the invention approach.
    # Setting it on agent_sim_learning strips the named-out predicates -
    # even goal predicates - from the agent's prompts/tools; tasks whose
    # goal atoms are stripped must then carry goal_nl. An empty list
    # keeps the approach's own default; ["none"] keeps no env predicate.
    # The continual arms default to none (agent_continual_approach).
    agent_sim_learn_kept_predicates_names: List[str] = []
    # Ablation axis ("the robot knows its own simulator"): when True,
    # copy the env's declared base-sim source modules
    # (``get_base_sim_source_files()``, e.g. pybullet_fan_base.py +
    # pybullet_env.py) into the sandbox's ./reference/base_sim/ for
    # every agent session (solve, explore, and synthesis). The
    # visibility split is structural: residual dynamics, task
    # generation, and goal semantics live in modules that are never
    # declared, so the provided files are byte-identical to the code
    # the base-sim rollouts execute. Envs that declare no source files
    # are unaffected.
    agent_sim_provide_base_sim_source = False
    # The continual model arm's copy of what EMPIRIC from assets
    # receives: the generic engine wrapper (pybullet_env.py, base_env.py),
    # the scene manifest (bodies, shapes, joints, colours; no masses,
    # frictions or damping) and the URDF and mesh files, under
    # ./reference/. The domain twin still backs the model. On the direct
    # agent (agent_continual_direct) the files are plain references:
    # no simulator, no model files, no gate; the agent only solves levels.
    continual_provide_scene_package = False

    # The baseline arms with no supplied simulator receive each level's
    # reward model, the public helper the EMPIRIC arms have: the direct
    # agent (agent_continual_direct) as the evaluate_trajectory tool,
    # the standalone arm (agent_continual_program_world_model) as
    # evaluate_trajectory in run_python. It returns only reward, solved
    # and a note. No engine backs it, so a rule that replays physics (the
    # domino push) is not checked, and the note says so. Direct + base
    # simulator (agent_continual_direct_base_sim) receives it as
    # evaluate_trajectory in run_python, where such a rule replays in the
    # supplied simulator. The other arms ignore the flag.
    continual_provide_reward_model = False
    # Whether the sandbox gets ./reference/skills.md, the public skill
    # reference that AgentBaseApproach supplies. EMPIRIC from assets and
    # its ablations do not get it; the rebuttal baselines (Direct, Direct
    # + scene, Standalone, Direct + base simulator) turn it off to match.
    continual_provide_skills_reference = True
    # Whether an arm without the scene loader still gets the scene of
    # every level played so far, ./reference/scene/levels/level_NN.json:
    # the level's manifest and the features its observed objects with a
    # static base had as the level began. The arms with
    # scene_manifest_loader get the files anyway; this gives them to the
    # baselines with the scene files (Direct + scene, Standalone, Direct +
    # base simulator) without the loader's other effects, and lists them
    # in the prompt's scene file list.
    continual_provide_level_scenes = False
    # Whether the arms with a supplied simulator (No learning,
    # agent_continual_from_assets_scene, and Direct + base simulator)
    # get the source of that simulator, as EMPIRIC from assets gets it:
    # ./reference/base_sim/{scene_base,pybullet_env,base_env}.py. The
    # prompt lists them as the simulator's source, for reference only;
    # the simulator loads the harness's own modules, never these copies.
    continual_provide_simulator_source = False
    # Whether the program world model arms load the agent's predicates.py
    # (LEARNED_PREDICATES) and tell the agent about it. Off for
    # Standalone of the rebuttal cohort: it invents no predicate, and
    # nothing it reads names predicates.py.
    program_world_model_invent_predicates = True

    # Realistic sim gap (predicators/pybullet_helpers/world_gap.py): the
    # live world differs from its nominal description in hidden ways
    # drawn once per run from seed + sim_gap_seed_offset. Movable bodies
    # are built up to sim_gap_geometry larger or smaller (relative size),
    # every body's mass and lateral friction are scaled by a factor in
    # [1 / (1 + x), 1 + x], and nonzero solver settings replace the
    # engine defaults. Planning twins, the scene manifest and the assets
    # stay nominal, so every arm starts from the same description.
    sim_gap = False
    sim_gap_geometry = 0.03
    sim_gap_mass = 0.25
    sim_gap_friction = 0.3
    sim_gap_solver_iterations = 0
    sim_gap_substeps = 0
    sim_gap_seed_offset = 0
    # The planning twin's calibration menu (world_gap.CalibrationMenu):
    # per-type mass_scale_<type> / friction_scale_<type> for movable
    # object types plus friction_scale_support, multipliers on the
    # nominal values the harness fits with the rest of the physical
    # parameters. Meant for the model arm under sim_gap.
    sim_calibration_menu = False

    @classmethod
    def get_arg_specific_settings(cls, args: Dict[str, Any]) -> Dict[str, Any]:
        """A workaround for global settings that are derived from the
        experiment-specific args."""

        derived = dict(
            # The method used for perception: now only "trivial" or "sokoban".
            perceiver=defaultdict(lambda: "trivial", {
                "sokoban": "sokoban",
                "kitchen": "kitchen",
            })[args.get("env", "")],
            # Horizon for each environment. When checking if a policy solves a
            # task, we run the policy for at most this many steps.
            horizon=defaultdict(
                lambda: 100,
                {
                    # For certain environments, actions are lower level, so
                    # tasks take more actions to complete.
                    "pybullet_cover": 1000,
                    "pybullet_blocks": 1000,
                    "pybullet_coffee": 2000,
                    "pybullet_balance": 2000,
                    "pybullet_grow": 2000,
                    "pybullet_circuit": 2000,
                    "pybullet_float": 2000,
                    "pybullet_domino_grid": 2000,
                    "pybullet_laser": 2000,
                    "pybullet_ants": 2000,
                    "pybullet_fan": 2000,
                    # Bridge plans are long (up to ~27 options in the
                    # full variant), each option ~60-100 low-level steps.
                    "pybullet_bridge": 3000,
                    "pybullet_balance2": 3000,
                    "pybullet_switch": 2000,
                    "pybullet_barrier": 2000,
                    # Busyboard plans are short in options (a few presses
                    # and a wait) but not in steps: a push is ~22 low-level
                    # steps and a lamp needs ~48 driven ones to light, so a
                    # three-press plan runs past the default 100 and every
                    # refinement would be rejected on the horizon check.
                    "pybullet_busyboard": 2000,
                    # A push is ~60 low-level steps and a slide settles
                    # within ~40 more; a four-tile level needs room for
                    # a few probes on top of its four pushes.
                    "pybullet_icerink": 2000,
                    # A cock-and-fire is ~60 steps plus a ~40-step
                    # flight and settle; a level allows a few shots.
                    "pybullet_launcher": 1500,
                    # A hover is ~60 steps; a level is a few hovers and
                    # jumps per piece.
                    "pybullet_magnets": 1500,
                    # A pick and a tie are ~150 steps; a level ties up to
                    # three balloons and waits for the box to settle.
                    "pybullet_balloons": 1500,
                    "doors": 1000,
                    "coffee": 1000,
                    "kitchen": 1000,
                    # For the very simple touch point environment, restrict
                    # the horizon to be shorter.
                    "touch_point": 15,
                    # Ditto for the simple grid row environment.
                    "grid_row": cls.grid_row_num_cells + 2,
                })[args.get("env", "")],

            # Maximum number of steps to roll out an option policy.
            max_num_steps_option_rollout=defaultdict(
                lambda: 1000,
                {
                    # For the stick button environment, limit the per-option
                    # horizon.
                    "stick_button": 50,
                    "pybullet_switch": 2000,
                    "pybullet_barrier": 2000,
                })[args.get("env", "")],

            # In SeSamE, when to propagate failures back up to the high level
            # search. Choices are: {"after_exhaust", "immediately", "never"}.
            sesame_propagate_failures=defaultdict(
                # Use "immediately" by default.
                lambda: "immediately",
                {
                    # We use a different strategy for cluttered_table because
                    # of the high likelihood of getting cyclic failures if you
                    # immediately raise failures, leading to unsolvable tasks.
                    "cluttered_table": "after_exhaust",
                    "cluttered_table_place": "after_exhaust",
                })[args.get("env", "")],

            # For learning-based approaches, the data collection strategy.
            offline_data_method=defaultdict(
                # Use only demonstrations by default.
                lambda: "demo",
                {
                    # Interactive learning project needs ground atom data.
                    "interactive_learning": "demo+ground_atoms",
                })[args.get("approach", "")],

            # The name of the option model used by the agent.
            option_model_name=defaultdict(
                lambda: "oracle",
                {
                    # For PyBullet environments, use non-PyBullet analogs.
                    "pybullet_cover": "oracle_cover",
                    "pybullet_blocks": "oracle_blocks",
                })[args.get("env", "")],

            # In SeSamE, the maximum number of skeletons optimized before
            # giving up. If 1, can only solve downward refinable tasks.
            sesame_max_skeletons_optimized=defaultdict(
                lambda: 8,
                {
                    # For these environments, allow more skeletons.
                    "coffee": 1000,
                    "pybullet_coffee": 100,
                    "pybullet_coffee_pixel": 100,
                    "exit_garage": 1000,
                    "tools": 1000,
                    "stick_button": 1000,
                    "stick_button_move": 1000
                })[args.get("env", "")],

            # In SeSamE, the maximum effort put into refining a single skeleton.
            # Concretely, this effort refers to the maximum number of calls to
            # the sampler on each step before backtracking.
            sesame_max_samples_per_step=defaultdict(
                lambda: 10,
                {
                    # For the tools environment, don't do any backtracking.
                    "tools": 1,
                })[args.get("env", "")],

            # Maximum number of skeletons used by ExpectedNodesScoreFunction.
            # If -1, defaults to CFG.sesame_max_skeletons_optimized.
            grammar_search_expected_nodes_max_skeletons=defaultdict(
                lambda: -1,
                {
                    # For the tools environment, keep it much lower.
                    "tools": 1,
                })[args.get("env", "")],

            # Factor to divide feature range by when instantiating predicates
            # of the form |t1.f1 - t2.f2| < c to indicate that t1.f1 and
            # t2.f2 are "touching" or close. E.g. for the predicate
            # |robot.x - button.x| < c in the StickButtonMovement env,
            # we set this constant to 1/60.0 because that will yield
            # |robot.x - button.x| < ((ub - lb)/60.0) + ub, which corresponds
            # to a predicate that correctly classifies when the robot and
            # button are touching.
            grammar_search_diff_features_const_multiplier=defaultdict(
                lambda: 1e-6,
                {"stick_button_move": 1 / 30.0})[args.get("env", "")],

            # Feature names to use as part of the EuclideanPredicateGrammar.
            # Each entry is (type1_feature1name, type1_feature2name,
            # type2_feature1name, type2_feature2name)
            grammar_search_euclidean_feature_names=defaultdict(
                lambda: [("x", "y", "x", "y")], {
                    "stick_button_move": [("x", "y", "x", "y"),
                                          ("x", "y", "tip_x", "tip_y")]
                })[args.get("env", "")],

            # Factor to divide feature range by when instantiating euclidean
            # predicates of the form
            # (t1.f1 - t2.f1)^2 + (t1.f2 - t2.f2)^2 < c^2 to indicate that
            # the euclidean distance between f1 and f2 is close enough that.
            # the two objects are "touching".
            grammar_search_euclidean_const_multiplier=defaultdict(
                lambda: 1e-6,
                {"stick_button_move": 1 / 250.0})[args.get("env", "")],

            # Parameters specific to the cover environment.
            # cover env parameters
            cover_num_blocks=defaultdict(lambda: 2, {
                "cover_place_hard": 1,
            })[args.get("env", "")],
            cover_num_targets=defaultdict(lambda: 2, {
                "cover_place_hard": 1,
            })[args.get("env", "")],
            cover_block_widths=defaultdict(lambda: [0.1, 0.07], {
                "cover_place_hard": [0.1],
            })[args.get("env", "")],
            cover_target_widths=defaultdict(lambda: [0.05, 0.03], {
                "cover_place_hard": [0.05],
            })[args.get("env", "")],
            cover_initial_holding_prob=defaultdict(lambda: 0.75, {
                "cover_place_hard": 0.0,
            })[args.get("env", "")],
        )
        # A benchmark arm is its approach with the settings of its table.
        derived.update(arm_settings(args.get("approach", "")))
        return derived


def arm_settings(approach: str) -> Dict[str, Any]:
    """The settings that make ``approach`` its benchmark arm, or none.

    The tables live in ``agent_sdk/arms.py``, which the sandbox's python
    may not import; there the settings keep their defaults.
    """
    try:
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.arms import ARM_SETTINGS
    except ImportError:
        return {}
    return dict(ARM_SETTINGS.get(approach, {}))


def get_allowed_query_type_names() -> Set[str]:
    """Get the set of names of query types that the teacher is allowed to
    answer, computed based on the configuration CFG."""
    if CFG.option_learner == "direct_bc":
        return {"PathToStateQuery"}
    if CFG.approach == "interactive_learning":
        return {"GroundAtomsHoldQuery"}
    if CFG.approach == "bridge_policy":
        return {"DemonstrationQuery"}
    if CFG.approach == "unittest":
        return {
            "GroundAtomsHoldQuery",
            "DemonstrationQuery",
            "PathToStateQuery",
            "_MockQuery",
        }
    return set()


_attr_to_value = {}
for _attr, _value in GlobalSettings.__dict__.items():
    if _attr.startswith("_"):
        continue
    assert _attr not in _attr_to_value  # duplicate attributes
    _attr_to_value[_attr] = _value
CFG = SimpleNamespace(**_attr_to_value)
