import multiprocessing as mp
import traceback
import numpy as np


def _step_and_autoreset(env, action):
    obs, reward, terminated, truncated, info = env.step(int(action))
    done = bool(terminated or truncated)
    info = dict(info)
    if done:
        info["terminal_observation"] = np.asarray(obs, dtype=np.float32)
        info["terminated"] = bool(terminated)
        info["truncated"] = bool(truncated)
        obs, reset_info = env.reset()
        info["reset_info"] = reset_info
        info["action_mask"] = reset_info.get("action_mask", np.ones(4, dtype=np.bool_))
    return np.asarray(obs, dtype=np.float32), float(reward), done, info


class SyncVectorEnv:
    def __init__(self, env_fns):
        if not env_fns:
            raise ValueError("At least one environment is required")
        self.envs = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)

    def reset(self, seed=None):
        results = [env.reset(None if seed is None else seed + i) for i, env in enumerate(self.envs)]
        return np.stack([x[0] for x in results]), [x[1] for x in results]

    def step(self, actions):
        if len(actions) != self.num_envs:
            raise ValueError("Action batch length must match num_envs")
        results = [_step_and_autoreset(env, action) for env, action in zip(self.envs, actions)]
        obs, rewards, dones, infos = zip(*results)
        return np.stack(obs), np.asarray(rewards, dtype=np.float32), np.asarray(dones, dtype=np.bool_), list(infos)

    def close(self):
        for env in self.envs:
            close = getattr(env, "close", None)
            if close:
                close()


def _worker(remote, parent_remote, env_fn):
    parent_remote.close()
    env = None
    try:
        env = env_fn()
        while True:
            command, payload = remote.recv()
            if command == "reset":
                remote.send(env.reset(payload))
            elif command == "step":
                remote.send(_step_and_autoreset(env, payload))
            elif command == "close":
                break
            else:
                raise RuntimeError(f"Unknown worker command: {command}")
    except EOFError:
        pass
    except BaseException:
        try:
            remote.send(("worker_error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        if env is not None and hasattr(env, "close"):
            env.close()
        remote.close()


class AsyncVectorEnv:
    """Process-based vector environment with deterministic reset seeds and auto-reset."""
    def __init__(self, env_fns, start_method="spawn"):
        if not env_fns:
            raise ValueError("At least one environment is required")
        self.num_envs = len(env_fns)
        context = mp.get_context(start_method)
        self.remotes, work_remotes = zip(*[context.Pipe() for _ in env_fns])
        self.processes = []
        for work_remote, remote, env_fn in zip(work_remotes, self.remotes, env_fns):
            process = context.Process(target=_worker, args=(work_remote, remote, env_fn), daemon=True)
            process.start()
            work_remote.close()
            self.processes.append(process)
        self.closed = False

    @staticmethod
    def _receive(remote):
        result = remote.recv()
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], str) and result[0] == "worker_error":
            raise RuntimeError(result[1])
        return result

    def reset(self, seed=None):
        for i, remote in enumerate(self.remotes):
            remote.send(("reset", None if seed is None else seed + i))
        results = [self._receive(remote) for remote in self.remotes]
        return np.stack([x[0] for x in results]), [x[1] for x in results]

    def step(self, actions):
        if len(actions) != self.num_envs:
            raise ValueError("Action batch length must match num_envs")
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", int(action)))
        results = [self._receive(remote) for remote in self.remotes]
        obs, rewards, dones, infos = zip(*results)
        return np.stack(obs), np.asarray(rewards, dtype=np.float32), np.asarray(dones, dtype=np.bool_), list(infos)

    def close(self):
        if self.closed:
            return
        self.closed = True
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
        for remote in self.remotes:
            remote.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.close()
