//// ============================================================================
//// main.cpp
//// ============================================================================
//#include "../include/mrgap_runner.h"
//#include <vector>
//#include <string>
//#include <iostream>
//
//int main() {
//	
//	std::vector<std::string> instance_type = {
//		"phase_1/inst_04_02_10_03_Mixed-",
//		"phase_1/inst_05_03_20_03_Mixed-",
//		"phase_1/inst_05_03_20_05_High-",
//		"phase_1/inst_06_04_20_03_Mixed-",
//	};
//
//
//	for (auto instance_class : instance_type) {
//		for (int instance_index = 1; instance_index <= 5; ++instance_index) {
//			const std::string full_name = instance_class + std::to_string(instance_index);
//			std::cout << "\n\n\n\n========== running instance: " << full_name
//				<< " ==========\n";
//			try {
//				run_mrgap(full_name);
//			}
//			catch (const std::exception& e) {
//				std::cerr << "Error occurred while running instance " << full_name << ": " << e.what() << "\n";
//			}
//		}
//	}
//	return 0;
//}