from __future__ import annotations
import argparse, random
from collections import deque
from dataclasses import dataclass
from typing import Deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
ACTIONS = ["L45", "L22", "FW", "R22", "R45"] # 5 actions in total
class DQN(nn.Module): # Dueling DQN network
    def __init__(self, in_dim=18, n_actions=5):
        super().__init__()

        self.feature = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        # value stream
        self.value = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1), # only single value output
        )
        #advantage stream
        self.advantage = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_actions), # one value per action obtained
        )
    def forward(self, x):
        f = self.feature(x)
        v = self.value(f)
        a = self.advantage(f)
        return v + (a - a.mean(dim=1, keepdim=True)) #combining value+advanatge
@dataclass
class Transition:
    s: np.ndarray
    a: int
    r: float
    s2: np.ndarray
    done: bool
class Replay:
    def __init__(self, cap: int = 50000): # stores past experiences
        self.buf: Deque[Transition] = deque(maxlen=cap)
    def add(self, t: Transition): #adding new experience
        self.buf.append(t)
    def sample(self, batch: int):
        #randomly picking up experiences
        idx = np.random.choice(len(self.buf), size=batch, replace=False)
        items = [self.buf[i] for i in idx]
        s = np.stack([it.s for it in items]).astype(np.float32)
        a = np.array([it.a for it in items], dtype=np.int64)
        r = np.array([it.r for it in items], dtype=np.float32)
        s2 = np.stack([it.s2 for it in items]).astype(np.float32)
        d = np.array([it.done for it in items], dtype=np.float32)
        return s, a, r, s2, d
    def __len__(self):
        return len(self.buf) #buffer size
def import_obelix(obelix_py: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="weights.pth")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--replay", type=int, default=50000)
    ap.add_argument("--warmup", type=int, default=5000)
    ap.add_argument("--target_sync", type=int, default=1000)
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_steps", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    OBELIX = import_obelix(args.obelix_py)
    device = torch.device("cpu")
    q = DQN().to(device) #main network
    tgt = DQN().to(device) #target network
    tgt.load_state_dict(q.state_dict()) #intialize same weigths
    tgt.eval()
    opt = optim.Adam(q.parameters(), lr=args.lr)
    replay = Replay(args.replay)
    steps = 0
    def eps_by_step(t): #linar epsilon decay
        if t >= args.eps_decay_steps:
            return args.eps_end
        frac = t / args.eps_decay_steps
        return args.eps_start + frac * (args.eps_end - args.eps_start)
    for ep in range(args.episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles= False,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
            seed=args.seed + ep,
        )
        s = env.reset(seed=args.seed + ep)
        ep_ret = 0.0 #shaped reward
        ep_ret_env = 0.0 # orginal env reward
        for _ in range(env.max_steps):
            eps = eps_by_step(steps)
            if np.random.rand()<eps: #current epsilon (Randomness)
                #selecting Action
                if np.sum(s[0:16]) == 0:
                    probs = [0.05, 0.1, 0.7, 0.1, 0.05] #tried different values, no sensor signal, promote FW
                else:
                    probs = [0.2, 0.2, 0.2, 0.2, 0.2] # uniform exploration
                a = np.random.choice(len(ACTIONS), p=probs)
            else:
                # choosing best action from the Q-network
                with torch.no_grad():
                    qs = q(torch.from_numpy(s).float().unsqueeze(0)).squeeze(0).numpy()
                a = int(np.argmax(qs))

            s2, r, done = env.step(ACTIONS[a], render=False)
            orig_r = r
            prev_signal = np.sum(s[0:16]) # previous sensor signal
            curr_signal = np.sum(s2[0:16]) # new sensor signal
            if curr_signal > prev_signal: # giving reward if new sensor signal is more
                r += 0.3
            elif curr_signal < prev_signal:
                r -= 0.1
            ep_ret += float(r)
            ep_ret_env += float(orig_r)
            replay.add(Transition(s=s, a=a, r=float(r), s2=s2, done=bool(done)))
            s = s2 #move to next state
            steps += 1 #step count increase
            if len(replay) >= max(args.warmup, args.batch):
                sb, ab, rb, s2b, db = replay.sample(args.batch)
                sb_t = torch.tensor(sb).float()
                ab_t = torch.tensor(ab).long()
                rb_t = torch.tensor(rb).float()
                s2b_t = torch.tensor(s2b).float()
                db_t = torch.tensor(db).float()
                #Target calculation
                with torch.no_grad():
                    next_q = q(s2b_t) #main network chooses action
                    next_a = torch.argmax(next_q, dim=1)
                    next_q_tgt = tgt(s2b_t) #target network chooses action
                    next_val = next_q_tgt.gather(1, next_a.unsqueeze(1)).squeeze(1)
                    y = rb_t + args.gamma * (1.0 - db_t) * next_val
                pred = q(sb_t).gather(1, ab_t.unsqueeze(1)).squeeze(1)
                loss = nn.functional.smooth_l1_loss(pred, y) #Huber loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 5.0)
                opt.step()
                if steps % args.target_sync == 0: #update target network periodically
                    tgt.load_state_dict(q.state_dict())
            if done:
                break
        if (ep + 1) % 20 == 0:
            print(f"Ep {ep+1}/{args.episodes} | shaped={ep_ret:.1f} | env={ep_ret_env:.1f} | eps={eps_by_step(steps):.3f}")
    torch.save(q.state_dict(), args.out) #saving the trained model
    print("Saved:", args.out)
if __name__ == "__main__":
    main()