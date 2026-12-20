# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RoboCasa365 task table (all 50 target tasks, standard library only).

Includes all 37 fixed-base tasks (screened under reach.REACH_M = 0.855 m) and all 13 mobile-base tasks
(marked mobile_base=True; those layouts place fixtures beyond fixed-base reach and require base navigation
in the full-body/mobile runtime).

horizon: the env steps of the task registry entry (robocasa/utils/dataset_registry.py), the budget.
type: "atomic" or "composite".
instruction: the task language instruction (ep_meta["lang"]) when constant across seeds, or a generic description
when instruction_varies=True (env.Episode.instruction returns the per-episode lang).
Seeds: TEST_SEEDS = 0..19 and TRAIN_SEEDS = 1000..1009 map through SEED_MAP[task][seed] to screened RoboCasa
environment seeds.
"""

TRAIN_SEEDS = DEV_SEEDS = tuple(range(1000, 1010))
TEST_SEEDS = tuple(range(20))

TASKS = {
    'PickPlaceCounterToCabinet': dict(
        robot='panda_omron', type='atomic', horizon=750, instruction_varies=True,
        instruction='Pick the object from the counter and place it in the cabinet.'),
    'OpenDrawer': dict(
        robot='panda_omron', type='atomic', horizon=750, instruction_varies=True,
        instruction='Open the drawer next to the robot.'),
    'TurnOnSinkFaucet': dict(
        robot='panda_omron', type='atomic', horizon=600,
        instruction='Turn on the sink faucet.'),
    'TurnOffStove': dict(
        robot='panda_omron', type='atomic', horizon=750, instruction_varies=True,
        instruction='Turn off the stove burner that is on.'),
    'PreSoakPan': dict(
        robot='panda_omron', type='composite', horizon=2400,
        instruction='Pick the pan and sponge and place them into the sink. Then turn on the water.'),
    'KettleBoiling': dict(
        robot='panda_omron', type='composite', horizon=1500,
        instruction='Pick the kettle from the counter and place it on a stove burner. Then turn the burner on.'),
    'PrepareCoffee': dict(
        robot='panda_omron', type='composite', horizon=1800,
        instruction='Pick the mug from the cabinet, place it under the coffee machine dispenser, and press the start button.'),
    'ArrangeTea': dict(
        robot='panda_omron', type='composite', horizon=2250,
        instruction='Pick the kettle from the counter and place it on the tray. Then pick the mug from the cabinet and place it on the tray. Then close the cabinet doors.'),
    'BreadSelection': dict(
        robot='panda_omron', type='composite', horizon=1950,
        instruction='From the different types of pastries on the counter, select a croissant and place it on the cutting board. Then retrieve a jar of jam from the cabinet and place it alongside the croissant on the cutting board.'),
    'CategorizeCondiments': dict(
        robot='panda_omron', type='composite', horizon=1650,
        instruction='Put the shaker and condiment bottle from the counter next to their counterparts in the cabinet.'),
    'CloseBlenderLid': dict(
        robot='panda_omron', type='atomic', horizon=900,
        instruction='Close the lid blender by securely placing the lid on top.'),
    'CloseFridge': dict(
        robot='panda_omron', type='atomic', horizon=900, instruction_varies=True,
        instruction='Close the fridge door or doors.'),
    'CloseToasterOvenDoor': dict(
        robot='panda_omron', type='atomic', horizon=450,
        instruction='Close the toaster oven door.'),
    'CoffeeSetupMug': dict(
        robot='panda_omron', type='atomic', horizon=600,
        instruction='Pick the mug from the counter and place it under the coffee machine dispenser.'),
    'CuttingToolSelection': dict(
        robot='panda_omron', type='composite', horizon=1200, instruction_varies=True,
        instruction="Place the appropriate cutting tool for cutting the vegetable's skin on the cutting board."),
    'HeatKebabSandwich': dict(
        robot='panda_omron', type='composite', horizon=2700,
        instruction='Pick up the kebab skewer and baguette bread, and place them inside the toaster oven. Close the toaster oven door and start by setting the timer.'),
    'LoadDishwasher': dict(
        robot='panda_omron', type='composite', horizon=1800,
        instruction='Pick up the cup and bowl from the counter, place them in the dishwasher, and close the dishwasher door.'),
    'OpenCabinet': dict(
        robot='panda_omron', type='atomic', horizon=1050, instruction_varies=True,
        instruction='Open the cabinet door or doors.'),
    'OpenStandMixerHead': dict(
        robot='panda_omron', type='atomic', horizon=450,
        instruction='Open the stand mixer head.'),
    'PanTransfer': dict(
        robot='panda_omron', type='composite', horizon=1800,
        instruction='Pick up the pan and dump the vegetables in it onto the plate. Then return the pan to the stove.'),
    'PickPlaceCounterToStove': dict(
        robot='panda_omron', type='atomic', horizon=600, instruction_varies=True,
        instruction='Pick the food item from the plate and place it in the pan.'),
    'PickPlaceDrawerToCounter': dict(
        robot='panda_omron', type='atomic', horizon=750, instruction_varies=True,
        instruction='Pick the object from the drawer and place it on the counter.'),
    'PickPlaceSinkToCounter': dict(
        robot='panda_omron', type='atomic', horizon=900, instruction_varies=True,
        instruction='Pick the object from the sink and place it on the plate located on the counter.'),
    'PickPlaceToasterToCounter': dict(
        robot='panda_omron', type='atomic', horizon=600,
        instruction='Place the toasted item on a plate.'),
    'RinseSinkBasin': dict(
        robot='panda_omron', type='composite', horizon=1350,
        instruction='Turn on the sink and manuever the spout to wash all locations of the sink basin.'),
    'SearingMeat': dict(
        robot='panda_omron', type='composite', horizon=4350, instruction_varies=True,
        instruction='Grab the pan from the cabinet and place it on the named burner on the stove. Then place the meat on the stove and turn the burner on.'),
    'SeparateFreezerRack': dict(
        robot='panda_omron', type='composite', horizon=2400, instruction_varies=True,
        instruction='Take the meat container and place it on the second highest rack of the freezer. Then take the vegetable container and place it on the highest rack of the freezer.'),
    'SetUpCuttingStation': dict(
        robot='panda_omron', type='composite', horizon=2400,
        instruction='Pick up the knife from the drawer and place it on the cutting board. Then place the meat from the plate to the cutting board.'),
    'SlideDishwasherRack': dict(
        robot='panda_omron', type='atomic', horizon=450, instruction_varies=True,
        instruction='Fully slide the top dishwasher rack in or out.'),
    'StackBowlsCabinet': dict(
        robot='panda_omron', type='composite', horizon=2100,
        instruction='Pick up the bowls on the counter and stack them on top of one another in the open cabinet. Place the smaller bowl on top of the larger bowl.'),
    'StirVegetables': dict(
        robot='panda_omron', type='composite', horizon=2400, instruction_varies=True,
        instruction='Put the two vegetables in the pot. Retrieve the spatula and lightly stir the vegetables in the pot.'),
    'TurnOnElectricKettle': dict(
        robot='panda_omron', type='atomic', horizon=450,
        instruction='Press down the lever to turn on the electric kettle.'),
    'TurnOnMicrowave': dict(
        robot='panda_omron', type='atomic', horizon=450,
        instruction='Press the start button on the microwave.'),
    'WaffleReheat': dict(
        robot='panda_omron', type='composite', horizon=4050,
        instruction='Open the microwave, place the bowl with waffle inside the microwave, then close the microwave door and turn it on.'),
    'WashFruitColander': dict(
        robot='panda_omron', type='composite', horizon=3150, instruction_varies=True,
        instruction='Put the colander in the sink, put the fruit in the colander, and turn on the sink faucet and pour water over the colander.'),
    'WashLettuce': dict(
        robot='panda_omron', type='composite', horizon=1650,
        instruction='Wash the lettuce in the sink by running water over it.'),
    'WeighIngredients': dict(
        robot='panda_omron', type='composite', horizon=3000, instruction_varies=True,
        instruction='Pick the item and place it on the digital scale for weighing, and close the cabinet.'),
    'NavigateKitchen': dict(
        robot='panda_omron', type='atomic', horizon=450, instruction_varies=True, mobile_base=True,
        instruction='Navigate to the named kitchen appliance.'),
    'DeliverStraw': dict(
        robot='panda_omron', type='composite', horizon=2550, mobile_base=True,
        instruction='Take a straw from the drawer in front and place it inside the glass cup on the dining counter.'),
    'GetToastedBread': dict(
        robot='panda_omron', type='composite', horizon=3000, mobile_base=True,
        instruction='Start the toaster. Once the lever pops up, take the bread to the plate on the dining counter.'),
    'PackIdenticalLunches': dict(
        robot='panda_omron', type='composite', horizon=3900, instruction_varies=True, mobile_base=True,
        instruction='Place one vegetable and one protein in each tupperware on the nearby counter, to pack two identical lunches.'),
    'ScrubCuttingBoard': dict(
        robot='panda_omron', type='composite', horizon=1200, mobile_base=True,
        instruction='Pick up the sponge from the counter and clean the cutting board by briefly scrubbing or pressing down on the cutting board. Once finished, release the sponge.'),
    'SteamInMicrowave': dict(
        robot='panda_omron', type='composite', horizon=2100, instruction_varies=True, mobile_base=True,
        instruction='Pick the vegetable from the sink and place it in the bowl. Then pick the bowl and place it in the microwave. Then close the microwave door and press the start button.'),
    'StoreLeftoversInBowl': dict(
        robot='panda_omron', type='composite', horizon=2550, instruction_varies=True, mobile_base=True,
        instruction='Pick the two food items from their plates and place them in the bowl. Then put the bowl in the fridge.'),
    'ArrangeBreadBasket': dict(
        robot='panda_omron', type='composite', horizon=4350, mobile_base=True,
        instruction='Open the cabinet, pick up the bread from the cabinet and place it in the basket. Then move the basket to the dining counter.'),
    'GarnishPancake': dict(
        robot='panda_omron', type='composite', horizon=2700, mobile_base=True,
        instruction='Take the strawberry from the fridge and place it on top of the pancake, located on the dining counter.'),
    'GatherTableware': dict(
        robot='panda_omron', type='composite', horizon=2250, mobile_base=True,
        instruction='Gather all objects into one cabinet and sort the glasses and bowls to opposite sides.'),
    'MakeIceLemonade': dict(
        robot='panda_omron', type='composite', horizon=3000, mobile_base=True,
        instruction='Grab a lemon wedge from the fridge and one ice cube from the ice bowl, and put them in the glass of lemonade.'),
    'PortionHotDogs': dict(
        robot='panda_omron', type='composite', horizon=2250, mobile_base=True,
        instruction='Place one bun and one sausage from the bowl on each plate.'),
    'RecycleBottlesByType': dict(
        robot='panda_omron', type='composite', horizon=2850, mobile_base=True,
        instruction='Move the plastic bottles in the middle to the plastics group, and the glass bottles in the middle to the glass group.'),
}

SEED_MAP = {
    'PickPlaceCounterToCabinet': {0: 0, 1: 1, 2: 2, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11, 11: 12, 12: 14, 13: 15, 14: 16, 15: 17, 16: 18, 17: 19, 18: 20, 19: 21, 1000: 1001, 1001: 1002, 1002: 1003, 1003: 1004, 1004: 1005, 1005: 1006, 1006: 1007, 1007: 1008, 1008: 1009, 1009: 1010},
    'OpenDrawer': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1004, 1004: 1005, 1005: 1006, 1006: 1007, 1007: 1008, 1008: 1009, 1009: 1010},
    'TurnOnSinkFaucet': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'TurnOffStove': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'PreSoakPan': {0: 1, 1: 2, 2: 3, 3: 4, 4: 6, 5: 7, 6: 9, 7: 10, 8: 12, 9: 14, 10: 15, 11: 18, 12: 19, 13: 22, 14: 24, 15: 25, 16: 26, 17: 28, 18: 30, 19: 31, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1006, 1006: 1007, 1007: 1010, 1008: 1011, 1009: 1012},
    'KettleBoiling': {0: 0, 1: 1, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 10, 9: 11, 10: 12, 11: 13, 12: 15, 13: 16, 14: 17, 15: 18, 16: 19, 17: 20, 18: 21, 19: 22, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1005, 1005: 1006, 1006: 1007, 1007: 1008, 1008: 1009, 1009: 1010},
    'PrepareCoffee': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'ArrangeTea': {0: 0, 1: 1, 2: 2, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 11, 9: 12, 10: 14, 11: 16, 12: 20, 13: 21, 14: 23, 15: 25, 16: 26, 17: 27, 18: 28, 19: 29, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1008, 1008: 1009, 1009: 1010},
    'BreadSelection': {0: 0, 1: 1, 2: 3, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 11, 9: 12, 10: 14, 11: 15, 12: 16, 13: 18, 14: 19, 15: 20, 16: 21, 17: 22, 18: 23, 19: 24, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1008, 1008: 1009, 1009: 1010},
    'CategorizeCondiments': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 14, 14: 15, 15: 16, 16: 17, 17: 18, 18: 19, 19: 20, 1000: 1001, 1001: 1002, 1002: 1003, 1003: 1004, 1004: 1005, 1005: 1006, 1006: 1007, 1007: 1008, 1008: 1009, 1009: 1010},
    'CloseBlenderLid': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'CloseFridge': {0: 8, 1: 12, 2: 19, 3: 50, 4: 59, 5: 62, 6: 79, 7: 82, 8: 91, 9: 100, 10: 111, 11: 124, 12: 134, 13: 153, 14: 167, 15: 170, 16: 171, 17: 178, 18: 179, 19: 199, 1000: 1005, 1001: 1010, 1002: 1012, 1003: 1013, 1004: 1042, 1005: 1056, 1006: 1057, 1007: 1072, 1008: 1077, 1009: 1094},
    'CloseToasterOvenDoor': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'CoffeeSetupMug': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'CuttingToolSelection': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 9, 9: 10, 10: 11, 11: 12, 12: 13, 13: 14, 14: 15, 15: 16, 16: 17, 17: 18, 18: 19, 19: 20, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1006, 1006: 1007, 1007: 1008, 1008: 1009, 1009: 1010},
    'HeatKebabSandwich': {0: 0, 1: 1, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11, 11: 12, 12: 13, 13: 14, 14: 15, 15: 16, 16: 17, 17: 19, 18: 21, 19: 22, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'LoadDishwasher': {0: 0, 1: 1, 2: 3, 3: 4, 4: 7, 5: 8, 6: 10, 7: 11, 8: 12, 9: 13, 10: 14, 11: 15, 12: 16, 13: 17, 14: 19, 15: 20, 16: 21, 17: 23, 18: 24, 19: 25, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1009, 1009: 1010},
    'OpenCabinet': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'OpenStandMixerHead': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'PanTransfer': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'PickPlaceCounterToStove': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'PickPlaceDrawerToCounter': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'PickPlaceSinkToCounter': {0: 1, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 11, 9: 12, 10: 14, 11: 15, 12: 16, 13: 18, 14: 19, 15: 20, 16: 21, 17: 22, 18: 23, 19: 24, 1000: 1001, 1001: 1002, 1002: 1003, 1003: 1004, 1004: 1005, 1005: 1006, 1006: 1007, 1007: 1008, 1008: 1010, 1009: 1011},
    'PickPlaceToasterToCounter': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'RinseSinkBasin': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 11, 11: 12, 12: 13, 13: 14, 14: 15, 15: 16, 16: 17, 17: 18, 18: 19, 19: 20, 1000: 1001, 1001: 1002, 1002: 1003, 1003: 1004, 1004: 1005, 1005: 1006, 1006: 1007, 1007: 1008, 1008: 1009, 1009: 1010},
    'SearingMeat': {0: 1, 1: 14, 2: 22, 3: 29, 4: 34, 5: 37, 6: 38, 7: 48, 8: 49, 9: 53, 10: 71, 11: 74, 12: 79, 13: 81, 14: 83, 15: 88, 16: 94, 17: 97, 18: 106, 19: 107, 1000: 1000, 1001: 1003, 1002: 1011, 1003: 1013, 1004: 1021, 1005: 1023, 1006: 1038, 1007: 1042, 1008: 1044, 1009: 1046},
    'SeparateFreezerRack': {0: 0, 1: 1, 2: 4, 3: 5, 4: 7, 5: 8, 6: 9, 7: 10, 8: 12, 9: 15, 10: 16, 11: 17, 12: 18, 13: 20, 14: 22, 15: 25, 16: 26, 17: 32, 18: 35, 19: 39, 1000: 1001, 1001: 1004, 1002: 1005, 1003: 1008, 1004: 1010, 1005: 1012, 1006: 1014, 1007: 1016, 1008: 1018, 1009: 1020},
    'SetUpCuttingStation': {0: 0, 1: 1, 2: 4, 3: 5, 4: 7, 5: 10, 6: 15, 7: 16, 8: 17, 9: 18, 10: 21, 11: 24, 12: 26, 13: 29, 14: 31, 15: 33, 16: 41, 17: 44, 18: 46, 19: 47, 1000: 1001, 1001: 1003, 1002: 1007, 1003: 1009, 1004: 1010, 1005: 1015, 1006: 1018, 1007: 1019, 1008: 1025, 1009: 1026},
    'SlideDishwasherRack': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'StackBowlsCabinet': {0: 0, 1: 1, 2: 2, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11, 11: 12, 12: 14, 13: 15, 14: 16, 15: 17, 16: 18, 17: 19, 18: 21, 19: 23, 1000: 1001, 1001: 1002, 1002: 1003, 1003: 1004, 1004: 1005, 1005: 1006, 1006: 1007, 1007: 1008, 1008: 1009, 1009: 1010},
    'StirVegetables': {0: 1, 1: 3, 2: 6, 3: 7, 4: 11, 5: 12, 6: 13, 7: 19, 8: 21, 9: 22, 10: 25, 11: 26, 12: 29, 13: 30, 14: 31, 15: 34, 16: 36, 17: 39, 18: 41, 19: 42, 1000: 1000, 1001: 1001, 1002: 1005, 1003: 1006, 1004: 1008, 1005: 1010, 1006: 1011, 1007: 1013, 1008: 1015, 1009: 1018},
    'TurnOnElectricKettle': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'TurnOnMicrowave': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'WaffleReheat': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 10, 10: 11, 11: 12, 12: 13, 13: 15, 14: 16, 15: 17, 16: 18, 17: 19, 18: 20, 19: 21, 1000: 1001, 1001: 1002, 1002: 1003, 1003: 1004, 1004: 1005, 1005: 1006, 1006: 1007, 1007: 1008, 1008: 1009, 1009: 1010},
    'WashFruitColander': {0: 0, 1: 1, 2: 3, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 11, 9: 12, 10: 13, 11: 14, 12: 15, 13: 19, 14: 22, 15: 23, 16: 24, 17: 25, 18: 27, 19: 28, 1000: 1001, 1001: 1002, 1002: 1005, 1003: 1006, 1004: 1008, 1005: 1013, 1006: 1014, 1007: 1015, 1008: 1016, 1009: 1017},
    'WashLettuce': {0: 0, 1: 1, 2: 3, 3: 4, 4: 6, 5: 7, 6: 8, 7: 9, 8: 11, 9: 13, 10: 14, 11: 15, 12: 16, 13: 17, 14: 19, 15: 20, 16: 23, 17: 25, 18: 29, 19: 31, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1004, 1004: 1005, 1005: 1007, 1006: 1008, 1007: 1010, 1008: 1011, 1009: 1013},
    'WeighIngredients': {0: 0, 1: 1, 2: 2, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 10, 9: 11, 10: 12, 11: 14, 12: 15, 13: 16, 14: 17, 15: 18, 16: 19, 17: 20, 18: 21, 19: 22, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'NavigateKitchen': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'DeliverStraw': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'GetToastedBread': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'PackIdenticalLunches': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'ScrubCuttingBoard': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'SteamInMicrowave': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'StoreLeftoversInBowl': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'ArrangeBreadBasket': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'GarnishPancake': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'GatherTableware': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'MakeIceLemonade': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'PortionHotDogs': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
    'RecycleBottlesByType': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004, 1005: 1005, 1006: 1006, 1007: 1007, 1008: 1008, 1009: 1009},
}
