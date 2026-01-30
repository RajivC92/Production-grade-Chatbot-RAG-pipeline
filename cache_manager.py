"""
Embedding Cache Management Utility
Provides tools for managing and analyzing embedding caches
"""

import os
import json
import argparse
from datetime import datetime, timedelta
from embedding_cache import create_embedding_cache, FileCache, MemoryCache


class CacheManager:
    """Utility class for managing embedding caches"""
    
    def __init__(self, cache_dir: str = ".embedding_cache"):
        self.cache_dir = cache_dir
        self.cache = create_embedding_cache(
            cache_type="file",
            cache_dir=cache_dir,
            enable_logging=False  # Quiet for management operations
        )
    
    def analyze_cache(self) -> dict:
        """Analyze cache contents and provide detailed statistics"""
        print(f"🔍 Analyzing cache in: {self.cache_dir}")
        
        stats = self.cache.export_stats()
        cache_stats = stats['cache_stats']
        
        # Get all cache entries for analysis
        keys = self.cache.backend.keys()
        
        analysis = {
            "basic_stats": cache_stats,
            "detailed_analysis": {
                "total_entries": len(keys),
                "source_type_breakdown": {},
                "age_distribution": {},
                "access_frequency": {},
                "file_size": 0
            }
        }
        
        # Analyze each cache entry
        source_types = {}
        access_counts = {}
        ages = {"0-1_days": 0, "1-7_days": 0, "7-30_days": 0, "30+_days": 0}
        
        for key in keys:
            entry = self.cache.backend.get(key)
            if entry:
                # Count by source type
                source_type = entry.source_type
                source_types[source_type] = source_types.get(source_type, 0) + 1
                
                # Count by access frequency
                access_range = self._get_access_range(entry.access_count)
                access_counts[access_range] = access_counts.get(access_range, 0) + 1
                
                # Count by age
                age_days = (datetime.now() - entry.timestamp).days
                if age_days < 1:
                    ages["0-1_days"] += 1
                elif age_days < 7:
                    ages["1-7_days"] += 1
                elif age_days < 30:
                    ages["7-30_days"] += 1
                else:
                    ages["30+_days"] += 1
        
        analysis["detailed_analysis"]["source_type_breakdown"] = source_types
        analysis["detailed_analysis"]["access_frequency"] = access_counts
        analysis["detailed_analysis"]["age_distribution"] = ages
        
        # Calculate cache directory size
        total_size = 0
        if os.path.exists(self.cache_dir):
            for filename in os.listdir(self.cache_dir):
                filepath = os.path.join(self.cache_dir, filename)
                if os.path.isfile(filepath):
                    total_size += os.path.getsize(filepath)
        
        analysis["detailed_analysis"]["file_size"] = total_size
        
        return analysis
    
    def _get_access_range(self, access_count: int) -> str:
        """Convert access count to range string"""
        if access_count == 0:
            return "0_accesses"
        elif access_count <= 5:
            return "1-5_accesses"
        elif access_count <= 20:
            return "6-20_accesses"
        else:
            return "20+_accesses"
    
    def print_analysis(self):
        """Print detailed cache analysis"""
        analysis = self.analyze_cache()
        
        print("=" * 60)
        print("📊 CACHE ANALYSIS REPORT")
        print("=" * 60)
        
        # Basic statistics
        basic = analysis["basic_stats"]
        detailed = analysis["detailed_analysis"]
        
        print(f"\n🗂️  Basic Statistics:")
        print(f"   Total Entries: {detailed['total_entries']}")
        print(f"   Cache Hits: {basic['hits']}")
        print(f"   Cache Misses: {basic['misses']}")
        print(f"   Hit Rate: {basic['hit_rate']:.1f}%")
        print(f"   Total Requests: {basic['total_requests']}")
        print(f"   Cost Saved: ${basic['total_cost_saved']:.4f}")
        
        # File size
        size_mb = detailed['file_size'] / (1024 * 1024)
        print(f"   Cache Size: {size_mb:.2f} MB")
        
        # Source type breakdown
        print(f"\n📄 Source Type Breakdown:")
        for source_type, count in detailed['source_type_breakdown'].items():
            percentage = (count / detailed['total_entries']) * 100
            print(f"   {source_type}: {count} ({percentage:.1f}%)")
        
        # Age distribution
        print(f"\n📅 Age Distribution:")
        for age_range, count in detailed['age_distribution'].items():
            if detailed['total_entries'] > 0:
                percentage = (count / detailed['total_entries']) * 100
                print(f"   {age_range}: {count} ({percentage:.1f}%)")
        
        # Access frequency
        print(f"\n🎯 Access Frequency:")
        for freq_range, count in detailed['access_frequency'].items():
            if detailed['total_entries'] > 0:
                percentage = (count / detailed['total_entries']) * 100
                print(f"   {freq_range}: {count} ({percentage:.1f}%)")
        
        # Recommendations
        self._print_recommendations(analysis)
    
    def _print_recommendations(self, analysis):
        """Print optimization recommendations"""
        print(f"\n💡 Recommendations:")
        
        detailed = analysis["detailed_analysis"]
        basic = analysis["basic_stats"]
        
        # Hit rate recommendations
        if basic['hit_rate'] < 30:
            print("   • Low hit rate - consider processing similar content")
        elif basic['hit_rate'] > 80:
            print("   • Excellent hit rate - cache is very effective")
        
        # Age recommendations
        ages = detailed['age_distribution']
        old_entries = ages.get("30+_days", 0)
        if old_entries > detailed['total_entries'] * 0.3:
            print("   • Many old entries - consider cleanup to save space")
        
        # Access frequency recommendations
        access_freq = detailed['access_frequency']
        unused = access_freq.get("0_accesses", 0)
        if unused > detailed['total_entries'] * 0.2:
            print("   • Many unused entries - cleanup could improve efficiency")
        
        # Size recommendations
        size_mb = detailed['file_size'] / (1024 * 1024)
        if size_mb > 100:
            print("   • Large cache size - consider periodic cleanup")
    
    def cleanup_old_entries(self, days: int = 30) -> int:
        """Remove entries older than specified days"""
        print(f"🧹 Cleaning up entries older than {days} days...")
        removed_count = self.cache.cleanup_old_entries(days)
        print(f"✅ Removed {removed_count} old entries")
        return removed_count
    
    def cleanup_unused_entries(self) -> int:
        """Remove entries that have never been accessed"""
        print("🧹 Cleaning up unused entries...")
        
        keys = self.cache.backend.keys()
        removed_count = 0
        
        for key in keys:
            entry = self.cache.backend.get(key)
            if entry and entry.access_count == 0:
                self.cache.backend.delete(key)
                removed_count += 1
        
        print(f"✅ Removed {removed_count} unused entries")
        return removed_count
    
    def clear_cache(self):
        """Clear all cache entries"""
        print("🗑️ Clearing all cache entries...")
        self.cache.clear_cache()
        print("✅ Cache cleared successfully")
    
    def export_stats(self, output_file: str = None):
        """Export cache statistics to JSON file"""
        analysis = self.analyze_cache()
        
        if not output_file:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"cache_analysis_{timestamp}.json"
        
        with open(output_file, 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        
        print(f"📊 Cache analysis exported to: {output_file}")


def main():
    """Command line interface for cache management"""
    parser = argparse.ArgumentParser(description="Embedding Cache Management Utility")
    parser.add_argument("--cache-dir", default=".embedding_cache", help="Cache directory path")
    parser.add_argument("--action", choices=[
        "analyze", "cleanup-old", "cleanup-unused", "clear", "export"
    ], default="analyze", help="Action to perform")
    parser.add_argument("--days", type=int, default=30, help="Days threshold for cleanup-old")
    parser.add_argument("--output", help="Output file for export action")
    
    args = parser.parse_args()
    
    # Create cache manager
    manager = CacheManager(args.cache_dir)
    
    # Perform requested action
    if args.action == "analyze":
        manager.print_analysis()
    
    elif args.action == "cleanup-old":
        manager.cleanup_old_entries(args.days)
    
    elif args.action == "cleanup-unused":
        manager.cleanup_unused_entries()
    
    elif args.action == "clear":
        confirm = input("⚠️  Are you sure you want to clear the entire cache? (y/N): ")
        if confirm.lower() == 'y':
            manager.clear_cache()
        else:
            print("❌ Cache clear cancelled")
    
    elif args.action == "export":
        manager.export_stats(args.output)


if __name__ == "__main__":
    main()