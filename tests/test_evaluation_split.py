import unittest

from cognitive_companion.evaluation import split_sessions


class SplitSessionsTest(unittest.TestCase):
    def test_only_session_zero_from_each_user_is_calibration(self):
        keys = [(user_id, session_id) for user_id in range(3) for session_id in range(4)]

        calibration, test = split_sessions(keys)

        self.assertEqual(calibration, [(0, 0), (1, 0), (2, 0)])
        self.assertEqual(
            test,
            [
                (0, 1), (0, 2), (0, 3),
                (1, 1), (1, 2), (1, 3),
                (2, 1), (2, 2), (2, 3),
            ],
        )

    def test_custom_calibration_sessions_are_supported(self):
        keys = [(user_id, session_id) for user_id in range(2) for session_id in range(3)]

        calibration, test = split_sessions(keys, calibration_sessions=(0, 2))

        self.assertEqual(calibration, [(0, 0), (0, 2), (1, 0), (1, 2)])
        self.assertEqual(test, [(0, 1), (1, 1)])


if __name__ == "__main__":
    unittest.main()
