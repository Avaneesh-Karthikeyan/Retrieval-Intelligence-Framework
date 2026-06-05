import csv
import os
from collections import defaultdict

class ResultAnalyzer:
    def __init__(self, output_dir: str = "data/processed/benchmark_results"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.results = []
        
    def add_result(self, pipeline_name: str, query: str, target_source: str, scores: dict):
        res = {
            "pipeline": pipeline_name,
            "query": query,
            "target_source": target_source
        }
        res.update(scores)
        self.results.append(res)
        
    def generate_reports(self):
        if not self.results:
            print("No results to analyze.")
            return
            
        retrieval_csv = os.path.join(self.output_dir, "retrieval_scores.csv")
        latency_csv = os.path.join(self.output_dir, "latency_scores.csv")
        answer_csv = os.path.join(self.output_dir, "answer_scores.csv")
        
        # Write Retrieval Scores
        with open(retrieval_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Pipeline", "Query", "Target Source", "Hit Rate", "Context Relevance"])
            for r in self.results:
                writer.writerow([r["pipeline"], r["query"], r["target_source"], r["retrieval_hit_rate"], r["context_relevance"]])
                
        # Write Latency Scores
        with open(latency_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Pipeline", "Query", "Retrieval Latency", "Generation Latency", "Total Latency"])
            for r in self.results:
                writer.writerow([r["pipeline"], r["query"], r["retrieval_latency"], r["generation_latency"], r["total_latency"]])
                
        # Write Answer Scores
        with open(answer_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Pipeline", "Query", "Answer Length", "Hallucination Flag"])
            for r in self.results:
                writer.writerow([r["pipeline"], r["query"], r["answer_length"], r["hallucination_flag"]])
                
        print(f"\nGenerated CSV reports in {self.output_dir}")
        
    def print_summary(self):
        summary = defaultdict(lambda: {"hits": 0, "count": 0, "ret_lat": 0, "gen_lat": 0, "total_lat": 0, "hallucinations": 0})
        
        for r in self.results:
            p = r["pipeline"]
            summary[p]["hits"] += r["retrieval_hit_rate"]
            summary[p]["count"] += 1
            summary[p]["ret_lat"] += r["retrieval_latency"]
            summary[p]["gen_lat"] += r["generation_latency"]
            summary[p]["total_lat"] += r["total_latency"]
            if r["hallucination_flag"]:
                summary[p]["hallucinations"] += 1
                
        print("\n--- Benchmark Summary ---")
        print(f"{'Pipeline':<15} | {'Avg Hit Rate':<12} | {'Ret Lat(s)':<10} | {'Gen Lat(s)':<10} | {'Total Lat(s)':<12} | {'Hallucinations'}")
        print("-" * 85)
        for p, data in summary.items():
            avg_hit = data["hits"] / data["count"] if data["count"] else 0
            avg_ret = data["ret_lat"] / data["count"] if data["count"] else 0
            avg_gen = data["gen_lat"] / data["count"] if data["count"] else 0
            avg_tot = data["total_lat"] / data["count"] if data["count"] else 0
            hal = data["hallucinations"]
            print(f"{p:<15} | {avg_hit:<12.2f} | {avg_ret:<10.2f} | {avg_gen:<10.2f} | {avg_tot:<12.2f} | {hal}")
