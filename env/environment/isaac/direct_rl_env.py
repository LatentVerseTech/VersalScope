from isaaclab.envs.direct_rl_env import DirectRLEnv
from time import monotonic


class CustomDirectRLEnv(DirectRLEnv):
    def render_update(self):
        self.sim.render()
        self._kit_update_at = monotonic()

    def physics_step(self):
        """Complete one solver step before acquiring GPU contact tensors."""
        self._sim_step_counter += 1
        self.sim.step(render=False)
        self.scene.update(dt=self.physics_dt)
        sample = getattr(self.sim, '_capability_tool_post_step', None)
        if sample is not None:
            sample(self.physics_dt)
        # Long unrendered preparation still needs Kit's event loop. Otherwise
        # its hang detector kills an actively progressing physics rollout
        # after 120 seconds. IsaacLab.render() pumps Kit with physics paused;
        # it neither adds a physics tick nor records an observation frame.
        now = monotonic()
        if not hasattr(self, '_kit_update_at'):
            self._kit_update_at = now
        elif now-self._kit_update_at >= 5.:
            self.render_update()

    def sim_step(self, render: bool = True):
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        for _ in range(self.cfg.decimation):
            drive = getattr(self, '_evaluation_drive', None)
            if drive is not None:
                drive.before_physics()
            self.scene.write_data_to_sim()
            self.physics_step()
            if (
                self.cfg.sim.render_interval > 0
                and self._sim_step_counter % self.cfg.sim.render_interval == 0
                and is_rendering
                and render
            ):
                self.render_update()

        self.episode_length_buf += 1
        self.common_step_counter += 1

        if self.cfg.events:
            if "interval" in self.event_manager.available_modes:
                self.event_manager.apply(mode="interval", dt=self.step_dt)

        return self.extras
