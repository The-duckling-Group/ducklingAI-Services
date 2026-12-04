use std::sync::Arc;

use serde::Serialize;
use sysinfo::{MemoryRefreshKind, RefreshKind, System};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryFeasibility {
    Optimal,
    Tight,
    Insufficient,
}

#[derive(Debug, Clone, Serialize)]
pub struct HardwareInfo {
    pub arch: String,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub recommended_threads: u32,
    pub total_ram_mb: u64,
    pub available_ram_mb: u64,
    pub used_ram_mb: u64,
    pub total_swap_mb: u64,
    pub used_swap_mb: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HardwareAssessment {
    pub hardware_capable: bool,
    pub can_load_now: bool,
    pub feasibility: MemoryFeasibility,
    pub required_ram_mb: u64,
    pub recommended_ram_mb: u64,
    pub reserve_system_ram_mb: u64,
    pub available_ram_mb: u64,
    pub total_ram_mb: u64,
    pub warnings: Vec<String>,
}

/// Abstraction over system hardware/memory probing for testability.
pub trait HardwareProbe: Send + Sync {
    fn snapshot(&self) -> HardwareInfo;
}

#[derive(Debug, Default)]
pub struct SystemHardwareProbe;

impl HardwareProbe for SystemHardwareProbe {
    fn snapshot(&self) -> HardwareInfo {
        let mut sys = System::new_with_specifics(
            RefreshKind::nothing()
                .with_memory(MemoryRefreshKind::everything())
                .with_cpu(sysinfo::CpuRefreshKind::nothing()),
        );
        sys.refresh_memory();
        sys.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());

        let total_ram_mb = sys.total_memory() / (1024 * 1024);
        let available_ram_mb = sys.available_memory() / (1024 * 1024);
        let used_ram_mb = sys.used_memory() / (1024 * 1024);
        let total_swap_mb = sys.total_swap() / (1024 * 1024);
        let used_swap_mb = sys.used_swap() / (1024 * 1024);

        let logical_cores = sys.cpus().len().max(1);
        let physical_cores = sys.physical_core_count().unwrap_or(logical_cores).max(1);
        let cpu_brand = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Unknown CPU".to_string());

        // Leave at least 1 core for the desktop UI & system services.
        let recommended_threads = (physical_cores.saturating_sub(1)).clamp(1, 8) as u32;

        HardwareInfo {
            arch: std::env::consts::ARCH.to_string(),
            cpu_brand,
            physical_cores,
            logical_cores,
            recommended_threads,
            total_ram_mb,
            available_ram_mb,
            used_ram_mb,
            total_swap_mb,
            used_swap_mb,
        }
    }
}

#[derive(Clone)]
pub struct HardwareMonitor {
    probe: Arc<dyn HardwareProbe>,
}

impl Default for HardwareMonitor {
    fn default() -> Self {
        Self::new(Arc::new(SystemHardwareProbe))
    }
}

impl HardwareMonitor {
    pub fn new(probe: Arc<dyn HardwareProbe>) -> Self {
        Self { probe }
    }

    pub fn info(&self) -> HardwareInfo {
        self.probe.snapshot()
    }

    /// Evaluates whether the system can safely load and run a model without
    /// risking memory pressure or freezing the ducklingOS desktop.
    pub fn assess_for_model(
        &self,
        required_ram_mb: u64,
        recommended_ram_mb: u64,
        reserve_system_ram_mb: u64,
    ) -> HardwareAssessment {
        let info = self.info();
        let mut warnings = Vec::new();

        let min_total_needed = required_ram_mb.saturating_add(reserve_system_ram_mb);
        let hardware_capable = info.total_ram_mb >= min_total_needed;
        let can_load_now = info.available_ram_mb >= min_total_needed;

        let feasibility = if !can_load_now {
            if !hardware_capable {
                warnings.push(format!(
                    "System total RAM ({} MB) is below the minimum {} MB required ({} MB model + {} MB OS reserve).",
                    info.total_ram_mb, min_total_needed, required_ram_mb, reserve_system_ram_mb
                ));
            } else {
                warnings.push(format!(
                    "Available RAM ({} MB) is below the {} MB needed ({} MB model + {} MB OS reserve). Close other applications before running inference.",
                    info.available_ram_mb, min_total_needed, required_ram_mb, reserve_system_ram_mb
                ));
            }
            MemoryFeasibility::Insufficient
        } else if info.available_ram_mb < recommended_ram_mb.saturating_add(reserve_system_ram_mb) {
            warnings.push(format!(
                "Available RAM ({} MB) is below the recommended {} MB. Inference may be slower or compete with desktop applications.",
                info.available_ram_mb,
                recommended_ram_mb.saturating_add(reserve_system_ram_mb)
            ));
            MemoryFeasibility::Tight
        } else {
            MemoryFeasibility::Optimal
        };

        HardwareAssessment {
            hardware_capable,
            can_load_now,
            feasibility,
            required_ram_mb,
            recommended_ram_mb,
            reserve_system_ram_mb,
            available_ram_mb: info.available_ram_mb,
            total_ram_mb: info.total_ram_mb,
            warnings,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeProbe {
        total_mb: u64,
        available_mb: u64,
    }

    impl HardwareProbe for FakeProbe {
        fn snapshot(&self) -> HardwareInfo {
            HardwareInfo {
                arch: "x86_64".into(),
                cpu_brand: "Test CPU".into(),
                physical_cores: 8,
                logical_cores: 16,
                recommended_threads: 7,
                total_ram_mb: self.total_mb,
                available_ram_mb: self.available_mb,
                used_ram_mb: self.total_mb.saturating_sub(self.available_mb),
                total_swap_mb: 0,
                used_swap_mb: 0,
            }
        }
    }

    #[test]
    fn detects_insufficient_available_ram() {
        let monitor = HardwareMonitor::new(Arc::new(FakeProbe {
            total_mb: 16384,
            available_mb: 2500,
        }));
        let assessment = monitor.assess_for_model(3200, 6144, 1024);
        assert!(assessment.hardware_capable);
        assert!(!assessment.can_load_now);
        assert_eq!(assessment.feasibility, MemoryFeasibility::Insufficient);
        assert!(!assessment.warnings.is_empty());
    }

    #[test]
    fn detects_tight_and_optimal_ram() {
        let tight = HardwareMonitor::new(Arc::new(FakeProbe {
            total_mb: 8192,
            available_mb: 5000,
        }));
        let res = tight.assess_for_model(3200, 6144, 1024);
        assert!(res.can_load_now);
        assert_eq!(res.feasibility, MemoryFeasibility::Tight);

        let optimal = HardwareMonitor::new(Arc::new(FakeProbe {
            total_mb: 16384,
            available_mb: 10000,
        }));
        let res = optimal.assess_for_model(3200, 6144, 1024);
        assert!(res.can_load_now);
        assert_eq!(res.feasibility, MemoryFeasibility::Optimal);
        assert!(res.warnings.is_empty());
    }
}
