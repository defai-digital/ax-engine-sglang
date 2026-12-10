"""CPU checks for Thor address ownership and scheduler probe preflights."""
import ipaddress
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
import bench_thor_qsfp as qsfp


class ThorQSFPTests(unittest.TestCase):
    def setUp(self):
        self.network = ipaddress.ip_network("198.18.17.0/30")
        self.hosts = ("first", "second")
        self.events = []
        self.routes = [{"dst": "default"}, {"dst": "192.0.2.0/24"}]
        self.fail_add = False

    def ssh(self, host, *args, **_kwargs):
        if args[:3] == ("ip", "-j", "link"):
            stdout = json.dumps([{"flags": ["UP", "LOWER_UP"]}])
        elif args[:4] == ("ip", "-j", "-4", "address"):
            stdout = json.dumps([{"addr_info": []}])
        elif args[:4] == ("ip", "-j", "-4", "route"):
            stdout = json.dumps(self.routes)
        else:
            self.events.append((host, *args))
            if self.fail_add and host == "second" and "add" in args:
                raise subprocess.CalledProcessError(1, args)
            stdout = ""
        return subprocess.CompletedProcess(args, 0, stdout, "")

    def test_dedicated_link_adds_and_removes_only_its_addresses(self):
        with patch.object(qsfp, "ssh", side_effect=self.ssh):
            with qsfp.isolated_link(self.hosts, "mgbe0_0", self.network) as pair:
                self.assertEqual(pair, ["198.18.17.1", "198.18.17.2"])
                self.assertEqual(len(self.events), 2)
        self.assertEqual([
            (host, args[4], args[5]) for host, *args in self.events
        ], [
            ("first", "add", "198.18.17.1/30"), ("second", "add", "198.18.17.2/30"),
            ("second", "del", "198.18.17.2/30"), ("first", "del", "198.18.17.1/30"),
        ])

    def test_failed_second_add_cleans_up_first_address(self):
        self.fail_add = True
        with patch.object(qsfp, "ssh", side_effect=self.ssh):
            with self.assertRaises(subprocess.CalledProcessError), qsfp.isolated_link(
                    self.hosts, "mgbe0_0", self.network):
                self.fail("should not reach a test with only one address")
        self.assertEqual(self.events[-1], (
            "first", "sudo", "-n", "ip", "address", "del", "198.18.17.1/30", "dev", "mgbe0_0"
        ))

    def test_overlapping_route_prevents_all_changes(self):
        self.routes.append({"dst": "198.18.16.0/23"})
        with patch.object(qsfp, "ssh", side_effect=self.ssh):
            with self.assertRaisesRegex(RuntimeError, "overlaps"), qsfp.isolated_link(
                    self.hosts, "mgbe0_0", self.network):
                self.fail("should not reach a conflicting test subnet")
        self.assertEqual(self.events, [])

    def test_nccl_bootstrap_and_socket_log_use_confirmed_format(self):
        network_log = "NCCL INFO NET/Socket : Using [0]mgbe0_0:198.18.17.1<0>"
        sockets = "0 0 [::ffff:198.18.17.1]:12345 [::ffff:198.18.17.2]:23456"
        for spelling in ("Bootstrap:", "Bootstrap :"):
            log = f"NCCL INFO {spelling} Using mgbe0_0:198.18.17.1<0>\n{network_log}"
            evidence = qsfp.socket_evidence(log, sockets, "mgbe0_0", "198.18.17.1", "198.18.17.2")
            self.assertTrue(all(evidence.values()))
            wrong = qsfp.socket_evidence(log, sockets, "enP2p1s0", "198.18.17.1", "198.18.17.2")
            self.assertFalse(wrong["bootstrap_on_interface"])
            self.assertFalse(wrong["socket_transport_on_interface"])


if __name__ == "__main__":
    unittest.main()
