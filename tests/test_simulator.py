import os
import shutil
import unittest
import uuid

import numpy as np
import pandas as pd
from pydantic import ValidationError

from agentlib.core import (
    Agent,
    Environment,
    Model,
    ModelConfig,
    ModelOutputs,
    ModelOutput,
    ModelInput,
    ModelInputs,
    datamodels,
)
from agentlib.modules.simulation.simulator import Simulator


# pylint: disable=missing-module-docstring,missing-class-docstring


class DummyModelConfig(ModelConfig):
    outputs: ModelOutputs = [
        ModelOutput(name="output", value=0),
        ModelOutput(name="output_2", value=0),
    ]
    inputs: ModelInputs = [ModelInput(name="input", value=0)]
    states: datamodels.ModelStates = [datamodels.ModelState(name="local", value=10)]
    parameters: datamodels.ModelParameters = [
        datamodels.ModelParameter(name="par", value=10)
    ]


class DummyModel(Model):
    config: DummyModelConfig

    def do_step(self, *, t_start, t_sample=None):
        pass

    def initialize(self, **kwargs):
        pass


class TimeModel(DummyModel):
    """Model with the end time of the last simulation step as output."""

    def do_step(self, *, t_start, t_sample=None):
        self.set("output", t_start + t_sample)


class TestSimulator(unittest.TestCase):
    def setUp(self) -> None:
        self.t_start = np.random.randint(2)
        self.t_stop = np.random.randint(self.t_start + 10, high=self.t_start + 10000)
        self.t_sample_communication = np.random.randint(1, high=self.t_stop - self.t_start)
        self.t_sample_simulation = np.random.randint(1, high=self.t_sample_communication)

        # Test model injection:
        self.workdir = os.path.join(os.getcwd(), "_temp_simulator_test")
        os.makedirs(self.workdir, exist_ok=True)
        self.model_config = {"type": {"file": __file__, "class_name": "DummyModel"}}

    def get_agent(self):
        env_config = {"rt": False, "factor": 1}
        agent_config = {"id": "TestAgent", "modules": []}
        env = Environment(config=env_config)
        return Agent(env=env, config=agent_config)

    def _get_module_cfg(self, **kwargs):
        """Dynamically build config to avoid duplicate code:"""
        return {
            "module_id": "Simulator",
            "type": "simulator",
            "model": kwargs.get("model_config", self.model_config),
            "t_start": kwargs.get("t_start", self.t_start),
            "t_stop": kwargs.get("t_stop", self.t_stop),
            "t_sample_communication": kwargs.get("t_sample", self.t_sample_communication),
            "t_sample_simulation": kwargs.get("t_sample_simulation", self.t_sample_simulation),
            "save_results": kwargs.get("save_results", True),
            "result_filename": kwargs.get(
                "result_filename", os.path.join(self.workdir, "temp_test_file.csv")
            ),
            "result_causalities": kwargs.get(
                "result_causalities", ["input", "parameter", "local", "output"]
            ),
            "measurement_uncertainty": 0.01,
            "inputs": [{"name": "input", "value": 10}],
            "outputs": [{"name": "output"}, {"name": "output_2"}],
            "capture_all_inputs": kwargs.get("capture_all_inputs", False),
            "write_results_delay": None
        }

    def test_simulator_parameters(self):
        """Test if the parameters are correctly set and accessible."""
        simulator = Simulator(config=self._get_module_cfg(), agent=self.get_agent())
        self.assertEqual(simulator.config.t_start, self.t_start)
        self.assertEqual(simulator.config.t_sample_communication, self.t_sample_communication)
        self.assertEqual(simulator.config.t_sample_simulation, self.t_sample_simulation)
        self.assertEqual(simulator.config.t_stop, self.t_stop)

    def test_simulation(self):
        simulator = Simulator(config=self._get_module_cfg(), agent=self.get_agent())
        step = simulator.process()
        next(step)
        res = simulator.get_results()
        self.assertEqual(res.iloc[-1]["input"], 10)

    def test_inputs_and_pars(self):
        simulator = Simulator(config=self._get_module_cfg(), agent=self.get_agent())
        simulator._callback_update_model_input(
            datamodels.AgentVariable(name="asdsa", value=100), name="input"
        )
        simulator._callback_update_model_parameter(
            datamodels.AgentVariable(name="dasdsafsa", value=100), name="par"
        )
        simulator.run()
        res = simulator.get_results()
        self.assertEqual(res.loc[:, "input"].dropna().iloc[-1], 100)
        self.assertEqual(res.loc[:, "par"].dropna().iloc[-1], 100)

    def test_save_results(self):
        simulator = Simulator(config=self._get_module_cfg(), agent=self.get_agent())
        step = simulator.process()
        next(step)
        # With save_results = True
        self.assertIsInstance(simulator.get_results(), pd.DataFrame)
        self.assertTrue(os.path.isfile(simulator.config.result_filename))
        # Now without results:
        simulator = Simulator(
            config=self._get_module_cfg(save_results=False), agent=self.get_agent()
        )
        self.assertIsNone(simulator.get_results())
        # Without save:
        simulator = Simulator(
            config=self._get_module_cfg(save_results=False), agent=self.get_agent()
        )
        step = simulator.process()
        next(step)
        self.assertIsNone(simulator.get_results())
        # Without filename:
        simulator = Simulator(
            config=self._get_module_cfg(result_filename=None), agent=self.get_agent()
        )
        step = simulator.process()
        next(step)
        self.assertIsInstance(simulator.get_results(), pd.DataFrame)

    def test_capture_all_inputs_true(self):
        """Test that inputs are captured immediately when capture_all_inputs=True."""
        agent = self.get_agent()
        simulator = Simulator(
            config=self._get_module_cfg(
                capture_all_inputs=True,
                result_filename=None,
                write_results_delay=self.t_sample_communication
            ),
            agent=agent,
        )
        agent.env.process(simulator.process())

        # Simulate an input change mid-simulation
        simulator.set("input", value=50)

        # Simulate long enough to trigger results writing
        agent.env.run(until=self.t_sample_communication + self.t_sample_simulation)

        res = simulator.get_results()

        # With capture_all_inputs=True, we should see rows where outputs are NaN
        # but inputs are captured (these are the immediate input captures)
        input_only_rows = res[res["output"].isna() & res["input"].notna()]
        self.assertGreater(len(input_only_rows), 0,
                           "Expected rows with captured inputs and NaN "
                           "outputs when capture_all_inputs=True")

        # Verify the new input value was captured
        self.assertIn(50, res["input"].dropna().values)

    def test_capture_all_inputs_false(self):
        """Test that inputs are only captured at communication steps when
        capture_all_inputs=False."""
        agent = self.get_agent()
        simulator = Simulator(
            config=self._get_module_cfg(
                capture_all_inputs=False,
                result_filename=None,
            ),
            agent=agent,
        )
        agent.env.process(simulator.process())

        # Simulate an input change mid-simulation
        simulator.set("input", value=50)

        # Simulate long enough to trigger results writing
        agent.env.run(until=self.t_sample_communication + self.t_sample_simulation)

        res = simulator.get_results()

        # Check that we don't have rows at non-communication times with only inputs
        for idx in res.index:
            if idx > 0 and idx % self.t_sample_communication != 0:
                self.fail(
                    f"Found input-only row at non-communication time {idx} "
                    f"when capture_all_inputs=False"
                )

    def test_capture_all_inputs_dataframe_structure(self):
        """Test that the resulting dataframe structure is correct in
        both capture modes."""
        for capture_mode in [True, False]:
            with self.subTest(capture_all_inputs=capture_mode):
                agent = self.get_agent()
                simulator = Simulator(
                    config=self._get_module_cfg(
                        capture_all_inputs=capture_mode,
                        result_filename=None,
                    ),
                    agent=agent,
                )

                # Run the full simulation
                simulator.run()
                res = simulator.get_results()

                # Verify basic dataframe structure
                self.assertIsInstance(res, pd.DataFrame)
                self.assertIn("input", res.columns)
                self.assertIn("output", res.columns)
                self.assertIn("output_2", res.columns)

                # Verify index is numeric (time-based)
                self.assertTrue(all(isinstance(idx, (int, float)) for idx in res.index))

                # Verify we have data
                self.assertGreater(len(res), 0)

                # Verify outputs are present at communication times
                t_comm = 2
                comm_times = [t for t in res.index if t > 0 and t % t_comm == 0]
                for t in comm_times:
                    if t in res.index:
                        self.assertTrue(
                            pd.notna(res.loc[t, "output"]),
                            f"Expected output at communication time {t}"
                        )

    def test_result_times(self):
        """Outputs must be stored at the time they belong to, with the inputs."""
        for offset, t_comm, t_sim in (
            (0, 60, 1),
            (0, 5, 2),
            (100, 60, 1),
            (0, 0.1, 0.1),
            (0, 0.5, 1),
            (0.25, 0.5, 0.1),
        ):
            for filename in (None, os.path.join(self.workdir, "times.csv")):
                with self.subTest(
                    offset=offset, t_comm=t_comm, t_sim=t_sim, filename=filename
                ):
                    config = self._get_module_cfg(
                        model_config={
                            "type": {"file": __file__, "class_name": "TimeModel"}
                        },
                        t_start=0,
                        t_stop=1000,
                        t_sample=t_comm,
                        t_sample_simulation=t_sim,
                        result_filename=filename,
                    )
                    config["overwrite_result_file"] = True
                    env = Environment(config={"rt": False, "offset": offset})
                    agent = Agent(env=env, config={"id": "TestAgent", "modules": []})
                    simulator = Simulator(config=config, agent=agent)
                    env.run(until=offset + 20.5 * t_comm)
                    res = simulator.get_results()

                    self.assertGreaterEqual(len(res), 21)
                    np.testing.assert_allclose(
                        res.index, offset + t_comm * np.arange(len(res))
                    )
                    np.testing.assert_allclose(res["output"].iloc[1:], res.index[1:])
                    # The inputs of the last row follow in the next step
                    self.assertTrue((res["input"].iloc[:-1] == 10).all())

    def test_result_times_real_time(self):
        """In real time, the inputs must be stored in the row of the outputs."""
        config = self._get_module_cfg(
            t_start=0,
            t_stop=1000,
            t_sample=0.1,
            t_sample_simulation=0.1,
            result_filename=None,
        )
        env = Environment(config={"rt": True, "strict": False})
        agent = Agent(env=env, config={"id": "TestAgent", "modules": []})
        simulator = Simulator(config=config, agent=agent)
        env.run(until=0.55)
        res = simulator.get_results()
        self.assertEqual(len(res), 7)
        self.assertTrue((res["input"].iloc[:-1] == 10).all())

    def test_wrong_causality(self):
        with self.assertRaises(ValidationError):
            Simulator(
                config=self._get_module_cfg(result_causalities=["notacausality"]),
                agent=self.get_agent(),
            )

    def test_no_files(self):
        simulator = Simulator(
            config=self._get_module_cfg(result_filename=None, save_results=True),
            agent=self.get_agent(),
        )
        self.assertIsNone(simulator.config.result_filename)

    def test_model_injection(self):
        """Test if model injection by file is possible."""
        # First check normal instance with class from this module:
        simulator = Simulator(
            config=self._get_module_cfg(result_filename=None, save_results=True),
            agent=self.get_agent(),
        )
        self.assertIsInstance(simulator.model, Model)

        # Now using a newly created python file
        custom_model_py = (
            "from agentlib.core import Model\n"
            "class DummyModel(Model):\n"
            "\tdef do_step(self, *, t_start, dt=None):\n"
            "\t\tpass\n"
            "\tdef initialize(self, **kwargs):\n"
            "\t\tpass"
        )
        fpath = os.path.join(self.workdir, f"{uuid.uuid4()}.py")
        with open(fpath, "w+") as file:
            file.write(custom_model_py)
        model_config = {"type": {"file": fpath, "class_name": "DummyModel"}}
        config = self._get_module_cfg(model_config=model_config)
        config["inputs"] = []
        simulator = Simulator(config=config, agent=self.get_agent())
        self.assertIsInstance(simulator.model, Model)

    def tearDown(self) -> None:
        """Remove files"""
        shutil.rmtree(self.workdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
