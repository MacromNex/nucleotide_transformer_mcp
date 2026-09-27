#!/usr/bin/env python3
"""Automated integration test runner for nucleotide-transformer MCP server."""

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

class MCPTestRunner:
    """Comprehensive test runner for the nucleotide-transformer MCP server."""

    def __init__(self, mcp_root: Path):
        self.mcp_root = mcp_root
        self.results = {
            "test_date": datetime.now().isoformat(),
            "server_path": str(mcp_root / "src" / "server.py"),
            "tests": {},
            "issues": [],
            "summary": {}
        }
        self.test_count = 0
        self.passed_count = 0

    def log_test(self, test_name: str, status: str, details: Dict = None):
        """Log a test result."""
        self.test_count += 1
        if status == "passed":
            self.passed_count += 1

        self.results["tests"][test_name] = {
            "status": status,
            "details": details or {},
            "timestamp": datetime.now().isoformat()
        }

        status_icon = "✅" if status == "passed" else "❌" if status == "failed" else "⚠️"
        print(f"{status_icon} {test_name}: {status.upper()}")
        if details and "error" in details:
            print(f"   Error: {details['error']}")

    def test_server_startup(self) -> bool:
        """Test that server starts and imports correctly."""
        try:
            result = subprocess.run(
                ["python", "-c", "from src.server import mcp; print('OK')"],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=self.mcp_root
            )

            if result.returncode == 0 and "OK" in result.stdout:
                self.log_test("server_startup", "passed", {
                    "output": result.stdout.strip(),
                    "import_time": "< 30s"
                })
                return True
            else:
                self.log_test("server_startup", "failed", {
                    "returncode": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr
                })
                return False

        except subprocess.TimeoutExpired:
            self.log_test("server_startup", "failed", {"error": "Import timeout > 30s"})
            return False
        except Exception as e:
            self.log_test("server_startup", "failed", {"error": str(e)})
            return False

    def test_tool_count(self) -> bool:
        """Test that expected number of tools are available."""
        try:
            result = subprocess.run(
                ["grep", "-c", "@mcp.tool()", "src/server.py"],
                capture_output=True,
                text=True,
                cwd=self.mcp_root
            )

            if result.returncode == 0:
                tool_count = int(result.stdout.strip())
                expected_count = 14  # Based on manual count

                if tool_count == expected_count:
                    self.log_test("tool_count", "passed", {
                        "found": tool_count,
                        "expected": expected_count
                    })
                    return True
                else:
                    self.log_test("tool_count", "failed", {
                        "found": tool_count,
                        "expected": expected_count,
                        "error": f"Tool count mismatch"
                    })
                    return False
            else:
                self.log_test("tool_count", "failed", {"error": "Could not count tools"})
                return False

        except Exception as e:
            self.log_test("tool_count", "failed", {"error": str(e)})
            return False

    def test_claude_mcp_registration(self) -> bool:
        """Test that server is registered with Claude Code."""
        try:
            result = subprocess.run(
                ["claude", "mcp", "list"],
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.returncode == 0 and "nucleotide-transformer" in result.stdout:
                # Check if server shows as connected
                if "✓ Connected" in result.stdout:
                    self.log_test("claude_registration", "passed", {
                        "status": "connected",
                        "output": result.stdout
                    })
                    return True
                else:
                    self.log_test("claude_registration", "failed", {
                        "status": "registered but not connected",
                        "output": result.stdout
                    })
                    return False
            else:
                self.log_test("claude_registration", "failed", {
                    "error": "Server not found in Claude MCP list",
                    "output": result.stdout,
                    "stderr": result.stderr
                })
                return False

        except subprocess.TimeoutExpired:
            self.log_test("claude_registration", "failed", {"error": "Claude MCP list timeout"})
            return False
        except Exception as e:
            self.log_test("claude_registration", "failed", {"error": str(e)})
            return False

    def test_example_data_exists(self) -> bool:
        """Test that required example data files exist."""
        required_files = [
            "examples/data/sample_sequences.txt",
            "scripts/dna_embedding.py",
            "scripts/attention_visualization.py",
            "scripts/nucleotide_prediction.py"
        ]

        missing_files = []
        for file_path in required_files:
            full_path = self.mcp_root / file_path
            if not full_path.exists():
                missing_files.append(file_path)

        if not missing_files:
            self.log_test("example_data", "passed", {
                "files_checked": len(required_files),
                "all_present": True
            })
            return True
        else:
            self.log_test("example_data", "failed", {
                "missing_files": missing_files,
                "checked": required_files
            })
            return False

    def test_dependencies(self) -> bool:
        """Test that required dependencies are installed."""
        required_packages = ["fastmcp", "loguru"]

        try:
            result = subprocess.run(
                ["python", "-c", f"import {', '.join(required_packages)}; print('OK')"],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=self.mcp_root
            )

            if result.returncode == 0 and "OK" in result.stdout:
                self.log_test("dependencies", "passed", {
                    "packages": required_packages,
                    "all_imported": True
                })
                return True
            else:
                self.log_test("dependencies", "failed", {
                    "packages": required_packages,
                    "error": result.stderr or result.stdout
                })
                return False

        except Exception as e:
            self.log_test("dependencies", "failed", {"error": str(e)})
            return False

    def test_job_directory(self) -> bool:
        """Test that job directory is accessible."""
        try:
            jobs_dir = self.mcp_root / "jobs"
            jobs_dir.mkdir(exist_ok=True)

            # Test write permissions
            test_file = jobs_dir / "test_write.tmp"
            test_file.write_text("test")
            test_file.unlink()

            self.log_test("job_directory", "passed", {
                "path": str(jobs_dir),
                "writable": True,
                "exists": True
            })
            return True

        except Exception as e:
            self.log_test("job_directory", "failed", {"error": str(e)})
            return False

    def run_all_tests(self) -> Dict[str, Any]:
        """Run all pre-integration tests."""
        print("🧪 Running nucleotide-transformer MCP Integration Tests")
        print("=" * 60)

        # Run tests in order
        tests = [
            ("Server Startup", self.test_server_startup),
            ("Tool Count", self.test_tool_count),
            ("Claude Registration", self.test_claude_mcp_registration),
            ("Example Data", self.test_example_data_exists),
            ("Dependencies", self.test_dependencies),
            ("Job Directory", self.test_job_directory)
        ]

        for test_name, test_func in tests:
            print(f"\n🔍 Running: {test_name}")
            try:
                test_func()
            except Exception as e:
                self.log_test(test_name.lower().replace(" ", "_"), "error", {"error": str(e)})

        # Generate summary
        self.results["summary"] = {
            "total_tests": self.test_count,
            "passed": self.passed_count,
            "failed": self.test_count - self.passed_count,
            "pass_rate": f"{(self.passed_count/self.test_count)*100:.1f}%" if self.test_count > 0 else "N/A",
            "ready_for_manual_testing": self.passed_count == self.test_count
        }

        print("\n" + "=" * 60)
        print(f"📊 Test Summary:")
        print(f"   Total Tests: {self.results['summary']['total_tests']}")
        print(f"   Passed: {self.results['summary']['passed']}")
        print(f"   Failed: {self.results['summary']['failed']}")
        print(f"   Pass Rate: {self.results['summary']['pass_rate']}")
        print(f"   Ready for Manual Testing: {'✅' if self.results['summary']['ready_for_manual_testing'] else '❌'}")

        return self.results

    def save_results(self, output_file: Path):
        """Save test results to file."""
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\n💾 Results saved to: {output_file}")

def main():
    """Main test execution."""
    mcp_root = Path(__file__).parent.parent
    runner = MCPTestRunner(mcp_root)

    results = runner.run_all_tests()

    # Save results
    output_file = Path("reports/integration_test_results.json")
    output_file.parent.mkdir(exist_ok=True)
    runner.save_results(output_file)

    # Exit with appropriate code
    sys.exit(0 if results["summary"]["ready_for_manual_testing"] else 1)

if __name__ == "__main__":
    main()