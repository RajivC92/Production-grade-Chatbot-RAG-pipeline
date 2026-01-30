"""
Production RAG Testing Suite
Comprehensive testing for enhanced RAG pipeline
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple
import time
from datetime import datetime
import json
import io

from enhanced_retrieval import EnhancedRetriever, RetrievalConfig, RetrievalResult
from production_config import ProductionRAGConfig, get_production_config


class RAGTester:
    """Comprehensive RAG testing and evaluation"""
    
    def __init__(self, retriever: EnhancedRetriever):
        self.retriever = retriever
        self.test_results = []
    
    def test_retrieval_quality(self, test_queries: List[str]) -> Dict[str, Any]:
        """Test retrieval quality with different configurations"""
        results = {
            "queries": test_queries,
            "configurations": [],
            "results": [],
            "metrics": {}
        }
        
        # Test different k values
        k_values = [3, 5, 7, 10]
        
        for k in k_values:
            config = RetrievalConfig(
                initial_k=k * 2,
                final_k=k,
                rerank_enabled=True,
                similarity_threshold=0.0
            )
            
            config_results = []
            total_time = 0
            
            for query in test_queries:
                start_time = time.time()
                retrieval_result = self.retriever.retrieve_enhanced(query, config)
                end_time = time.time()
                
                query_time = end_time - start_time
                total_time += query_time
                
                config_results.append({
                    "query": query,
                    "num_results": len(retrieval_result.chunks),
                    "avg_score": np.mean(retrieval_result.scores) if retrieval_result.scores else 0.0,
                    "max_score": np.max(retrieval_result.scores) if retrieval_result.scores else 0.0,
                    "retrieval_time": query_time,
                    "chunks_preview": [chunk[:100] + "..." for chunk in retrieval_result.chunks[:2]]
                })
            
            results["configurations"].append(f"k={k}")
            results["results"].append(config_results)
            results["metrics"][f"k={k}"] = {
                "avg_retrieval_time": total_time / len(test_queries),
                "avg_num_results": np.mean([r["num_results"] for r in config_results]),
                "avg_score": np.mean([r["avg_score"] for r in config_results])
            }
        
        return results
    
    def test_reranking_effectiveness(self, test_queries: List[str]) -> Dict[str, Any]:
        """Compare retrieval with and without re-ranking"""
        results = {
            "queries": test_queries,
            "comparisons": []
        }
        
        for query in test_queries:
            # Without re-ranking
            config_no_rerank = RetrievalConfig(
                initial_k=10,
                final_k=5,
                rerank_enabled=False
            )
            result_no_rerank = self.retriever.retrieve_enhanced(query, config_no_rerank)
            
            # With re-ranking
            config_with_rerank = RetrievalConfig(
                initial_k=10,
                final_k=5,
                rerank_enabled=True
            )
            result_with_rerank = self.retriever.retrieve_enhanced(query, config_with_rerank)
            
            # Calculate score improvements
            score_improvement = 0.0
            if result_no_rerank.scores and result_with_rerank.scores:
                avg_score_no_rerank = np.mean(result_no_rerank.scores)
                avg_score_with_rerank = np.mean(result_with_rerank.scores)
                score_improvement = ((avg_score_with_rerank - avg_score_no_rerank) / avg_score_no_rerank) * 100
            
            results["comparisons"].append({
                "query": query,
                "without_rerank": {
                    "avg_score": np.mean(result_no_rerank.scores) if result_no_rerank.scores else 0.0,
                    "chunks_preview": [chunk[:100] + "..." for chunk in result_no_rerank.chunks[:2]]
                },
                "with_rerank": {
                    "avg_score": np.mean(result_with_rerank.scores) if result_with_rerank.scores else 0.0,
                    "chunks_preview": [chunk[:100] + "..." for chunk in result_with_rerank.chunks[:2]]
                },
                "score_improvement_percent": score_improvement
            })
        
        return results
    
    def generate_test_report(self, test_results: Dict[str, Any]) -> str:
        """Generate a comprehensive test report"""
        report = f"""
# RAG System Test Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Test Summary
- Total test queries: {len(test_results.get('queries', []))}
- Configurations tested: {len(test_results.get('configurations', []))}

## Performance Metrics
"""
        
        if 'metrics' in test_results:
            for config, metrics in test_results['metrics'].items():
                report += f"""
### {config}
- Average retrieval time: {metrics['avg_retrieval_time']:.3f} seconds
- Average number of results: {metrics['avg_num_results']:.1f}
- Average relevance score: {metrics['avg_score']:.3f}
"""
        
        return report


def run_rag_testing_ui():
    """Streamlit UI for RAG testing"""
    st.header("🧪 RAG System Testing Suite")
    
    if 'enhanced_retriever' not in st.session_state:
        st.warning("⚠️ Please initialize the RAG system first in the main application.")
        return
    
    tester = RAGTester(st.session_state.enhanced_retriever)
    
    # Test configuration
    st.subheader("Test Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        test_type = st.selectbox(
            "Test Type",
            ["Retrieval Quality", "Re-ranking Effectiveness", "Configuration Comparison"]
        )
    
    with col2:
        num_test_queries = st.slider("Number of test queries", 1, 10, 3)
    
    # Test queries input
    st.subheader("Test Queries")
    
    default_queries = [
        "What are the main topics discussed?",
        "Can you explain the key concepts?",
        "What are the important findings or conclusions?"
    ]
    
    test_queries = []
    for i in range(num_test_queries):
        default_query = default_queries[i] if i < len(default_queries) else f"Test query {i+1}"
        query = st.text_input(f"Test Query {i+1}", value=default_query, key=f"test_query_{i}")
        if query.strip():
            test_queries.append(query.strip())
    
    # Run tests
    if st.button("🚀 Run Tests", type="primary"):
        if not test_queries:
            st.error("Please provide at least one test query.")
            return
        
        st.info(f"Running {test_type} tests with {len(test_queries)} queries...")
        
        try:
            with st.spinner("Testing in progress..."):
                if test_type == "Retrieval Quality":
                    results = tester.test_retrieval_quality(test_queries)
                    display_retrieval_quality_results(results)
                
                elif test_type == "Re-ranking Effectiveness":
                    results = tester.test_reranking_effectiveness(test_queries)
                    display_reranking_results(results)
                
                elif test_type == "Configuration Comparison":
                    results = tester.test_retrieval_quality(test_queries)
                    display_configuration_comparison(results)
                
                # Generate and offer report download
                report = tester.generate_test_report(results)
                st.download_button(
                    "📥 Download Test Report",
                    data=report,
                    file_name=f"rag_test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown"
                )
        
        except Exception as e:
            st.error(f"Testing failed: {str(e)}")


def display_retrieval_quality_results(results: Dict[str, Any]):
    """Display retrieval quality test results"""
    st.subheader("📊 Retrieval Quality Results")
    
    # Metrics comparison
    if 'metrics' in results:
        metrics_df = pd.DataFrame(results['metrics']).T
        st.dataframe(metrics_df)
        
        # Visualizations
        st.subheader("Performance Visualization")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.bar_chart(metrics_df['avg_retrieval_time'])
            st.caption("Average Retrieval Time by Configuration")
        
        with col2:
            st.bar_chart(metrics_df['avg_score'])
            st.caption("Average Relevance Score by Configuration")
    
    # Detailed results
    st.subheader("Detailed Results")
    
    for i, config in enumerate(results.get('configurations', [])):
        with st.expander(f"📋 {config} Results"):
            config_results = results['results'][i]
            
            for query_result in config_results:
                st.write(f"**Query:** {query_result['query']}")
                st.write(f"**Results:** {query_result['num_results']} chunks")
                st.write(f"**Avg Score:** {query_result['avg_score']:.3f}")
                st.write(f"**Time:** {query_result['retrieval_time']:.3f}s")
                
                if query_result['chunks_preview']:
                    st.write("**Preview:**")
                    for chunk in query_result['chunks_preview']:
                        st.write(f"- {chunk}")
                
                st.divider()


def display_reranking_results(results: Dict[str, Any]):
    """Display re-ranking effectiveness results"""
    st.subheader("🔄 Re-ranking Effectiveness Results")
    
    for comparison in results.get('comparisons', []):
        with st.expander(f"📋 Query: {comparison['query']}"):
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Without Re-ranking**")
                st.write(f"Avg Score: {comparison['without_rerank']['avg_score']:.3f}")
                st.write("Preview:")
                for chunk in comparison['without_rerank']['chunks_preview']:
                    st.write(f"- {chunk}")
            
            with col2:
                st.write("**With Re-ranking**")
                st.write(f"Avg Score: {comparison['with_rerank']['avg_score']:.3f}")
                st.write("Preview:")
                for chunk in comparison['with_rerank']['chunks_preview']:
                    st.write(f"- {chunk}")
            
            # Improvement metric
            improvement = comparison['score_improvement_percent']
            if improvement > 0:
                st.success(f"🔼 Score improvement: +{improvement:.1f}%")
            elif improvement < 0:
                st.warning(f"🔽 Score decrease: {improvement:.1f}%")
            else:
                st.info("📊 No significant change")


def display_configuration_comparison(results: Dict[str, Any]):
    """Display configuration comparison results"""
    st.subheader("⚖️ Configuration Comparison")
    
    # Create comparison DataFrame
    comparison_data = []
    
    for config, metrics in results.get('metrics', {}).items():
        comparison_data.append({
            'Configuration': config,
            'Avg Retrieval Time (s)': metrics['avg_retrieval_time'],
            'Avg Num Results': metrics['avg_num_results'],
            'Avg Score': metrics['avg_score']
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df)
    
    # Recommendations
    st.subheader("🎯 Recommendations")
    
    if not comparison_df.empty:
        best_speed = comparison_df.loc[comparison_df['Avg Retrieval Time (s)'].idxmin()]
        best_score = comparison_df.loc[comparison_df['Avg Score'].idxmax()]
        
        st.write(f"**Fastest Configuration:** {best_speed['Configuration']} ({best_speed['Avg Retrieval Time (s)']:.3f}s)")
        st.write(f"**Highest Quality:** {best_score['Configuration']} (score: {best_score['Avg Score']:.3f})")
        
        # Balance recommendation
        comparison_df['balance_score'] = (
            (1 - comparison_df['Avg Retrieval Time (s)'] / comparison_df['Avg Retrieval Time (s)'].max()) * 0.3 +
            (comparison_df['Avg Score'] / comparison_df['Avg Score'].max()) * 0.7
        )
        
        best_balance = comparison_df.loc[comparison_df['balance_score'].idxmax()]
        st.write(f"**Best Balance:** {best_balance['Configuration']} (recommended)")


if __name__ == "__main__":
    st.set_page_config(
        page_title="RAG Testing Suite",
        page_icon="🧪",
        layout="wide"
    )
    
    run_rag_testing_ui()