# imetro_behavior

Python based robotics behavior stack for [iMETRO](https://github.com/NASA-JSC-Robotics/imetro).

## Getting Started

This repo uses [Pixi](https://pixi.prefix.dev/latest/) to manage the environment, but can be brought into other projects as a regular set of ROS packages.

To get started,

1. Install Pixi: <https://pixi.prefix.dev/latest/installation/>

2. `pixi run build`

Then, you can open up a `pixi shell` and do all your development and testing there!

## Running the Core

Once you have your workspace built, you can run the 2 main applications.

```bash
ros2 run imetro_behavior run_behavior.py

ros2 run imetro_behavior behavior_gui.py
```

Or launch them both together!

```bash
ros2 launch imetro_behavior run_behavior.launch.xml gui:=true
```

The launch file also accepts these optional arguments:

* `namespace`: Namespace for the executor and GUI, for example to run one executor per robot.
* `behavior_config`: Path to your own behavior configuration file (imports and tree search paths).
* `use_sim_time`: Whether to use simulation time.

```bash
ros2 launch imetro_behavior run_behavior.launch.xml namespace:=my_robot behavior_config:=/path/to/config.yaml use_sim_time:=true
```

When namespaced, the action server moves accordingly, for example to `/my_robot/execute_behavior`.

One your behavior tree executor is up and running, you can send it an action goal.
For example,

```bash
ros2 action send_goal /execute_behavior imetro_behavior_msgs/action/ExecuteBehavior '{tree_file_name: nav_tree}'
```

The goal can also override the port values of the tree's main `BehaviorTree` with `input_mappings`.
Values are strings, as they would be written in the tree XML.

```bash
ros2 action send_goal /execute_behavior imetro_behavior_msgs/action/ExecuteBehavior \
  '{tree_file_name: my_tree, input_mappings: [{key: speed, value: "0.02"}]}'
```

## Running Behavior Trials

The `imetro_behavior_testing` package runs a behavior tree once per trial of a test file, with different parameters each time.
See [its README](src/imetro_behavior_testing/README.md).

## Developing

We use [pre-commit](https://github.com/pre-commit/pre-commit) inside the pixi configuration in this repo.

Rather than running `pre-commit` yourself, run it as a pixi task as follows.

```bash
pixi run lint
```

You should also run your tests locally before submitting a pull request.

```bash
pixi run test
```

## Documentation

Information on supported behaviors is available in [GitHub Pages](https://nasa-jsc-robotics.github.io/imetro_behavior/imetro_behavior.html).

To build the docs locally, use the pixi action:

```bash
pixi run -e docs build-docs
```

Which will drop the compiled pydocs pages into `docs/`.
