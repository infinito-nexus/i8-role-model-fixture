from __future__ import annotations

import unittest

from _running_fixture import RunningFixture


class ModelsDoorTest(RunningFixture, unittest.TestCase):
    def test_every_model_of_the_folder_is_listed(self) -> None:
        self.write("more.toml", 'models = ["another"]')

        listed = self.call("GET", "/v1/models").data

        self.assertEqual(
            [model["id"] for model in listed["data"]],
            ["another", "fixture-large", "fixture-small"],
        )

    def test_one_model_is_looked_up_by_its_name(self) -> None:
        self.assertEqual(
            self.call("GET", "/v1/models/fixture-large").data["id"], "fixture-large"
        )
        self.assertEqual(self.call("GET", "/v1/models/other").status, 404)

    def test_the_list_needs_a_key(self) -> None:
        self.assertEqual(self.call("GET", "/v1/models", headers={}).status, 401)
