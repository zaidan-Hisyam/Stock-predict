import pandas as pd

def process_datasets(sales_df, inventory_df, recipe_df=None):
    """
    Membersihkan data dan menggabungkan sales, inventory, dan (opsional) recipe mapping.
    Mendukung tipe Food (dengan recipe) dan Store/Warehouse (tanpa recipe).
    """
    # 1. Bersihkan Data (Drop NA)
    sales_df = sales_df.dropna()
    inventory_df = inventory_df.dropna()
    
    # Standardisasi nama kolom agar fleksibel (mendukung bahasa Indonesia / nama kolom lain)
    def standardize_cols(df):
        rename_dict = {}
        for col in df.columns:
            col_lower = col.lower().strip()
            # ID Produk/Barang
            if col_lower in ['id_produk', 'product_id', 'id_barang', 'item_id', 'kode_barang', 'kode', 'barcode', 'id']:
                rename_dict[col] = 'product_id'
            # Nama Produk/Barang/Bahan (untuk Inventory / Warehouse / Food Ingredients)
            elif col_lower in ['nama_produk', 'nama_barang', 'nama_bahan', 'item_name', 'product_name', 'ingredient_name', 'barang_name']:
                rename_dict[col] = 'ingredient_name'
            # Nama Menu (untuk Food finished items)
            elif col_lower in ['menu_name', 'nama_menu', 'menu']:
                rename_dict[col] = 'menu_name'
            # Tanggal Transaksi
            elif col_lower in ['transaction_date', 'tanggal_transaksi', 'date', 'tanggal', 'tgl']:
                rename_dict[col] = 'transaction_date'
            # Quantity Terjual
            elif col_lower in ['quantity_sold', 'jumlah_terjual', 'qty_sold', 'sold', 'terjual', 'jumlah']:
                rename_dict[col] = 'quantity_sold'
            # Stok Saat Ini
            elif col_lower in ['stock_current', 'stok_sekarang', 'stok', 'current_stock', 'stock', 'stok_saat_ini', 'stok_current', 'stok_akhir']:
                rename_dict[col] = 'stock_current'
            # Stok Minimum
            elif col_lower in ['minimum_stock', 'stok_minimum', 'min_stock', 'stok_min', 'safety_stock']:
                rename_dict[col] = 'minimum_stock'
            # Quantity Digunakan (Resep)
            elif col_lower in ['quantity_used', 'jumlah_dipakai', 'qty_used', 'porsi', 'takaran']:
                rename_dict[col] = 'quantity_used'
        return df.rename(columns=rename_dict)

    sales_df = standardize_cols(sales_df)
    inventory_df = standardize_cols(inventory_df)

    # Hubungkan sales dengan nama barang menggunakan product_id jika ingredient_name tidak ada di sales
    if 'ingredient_name' not in sales_df.columns and 'product_id' in sales_df.columns and 'product_id' in inventory_df.columns:
        if 'ingredient_name' in inventory_df.columns:
            id_to_name = inventory_df[['product_id', 'ingredient_name']].drop_duplicates()
            sales_df = sales_df.merge(id_to_name, on='product_id', how='left')

    # Hitung stock_current jika tidak ada secara eksplisit di dataset inventory
    if 'stock_current' not in inventory_df.columns:
        if 'stock_initial' in inventory_df.columns:
            if 'stock_in' in inventory_df.columns and 'stock_out' in inventory_df.columns:
                inventory_df['stock_current'] = inventory_df['stock_initial'] + inventory_df['stock_in'] - inventory_df['stock_out']
            else:
                inventory_df['stock_current'] = inventory_df['stock_initial']
        else:
            inventory_df['stock_current'] = 0

    if recipe_df is not None and not recipe_df.empty:
        recipe_df = standardize_cols(recipe_df.dropna())
        # 2. Merge Sales dengan Recipe untuk mendapatkan penggunaan bahan
        merged_sales = sales_df.merge(recipe_df, on="menu_name", how="left")
        merged_sales['total_ingredient_used'] = merged_sales['quantity_sold'] * merged_sales['quantity_used']
    else:
        # Jika tidak ada recipe, berarti item_name/menu_name di sales adalah nama barang di inventory
        merged_sales = sales_df.copy()
        
        # Jika setelah standardisasi kolom 'ingredient_name' tidak ada tapi ada 'menu_name', salin dari menu_name
        if 'ingredient_name' not in merged_sales.columns and 'menu_name' in merged_sales.columns:
            merged_sales['ingredient_name'] = merged_sales['menu_name']
            
        merged_sales['total_ingredient_used'] = merged_sales['quantity_sold']

    # 3. Agregasi Total Pemakaian per Bahan per Hari
    if 'transaction_date' not in merged_sales.columns or 'ingredient_name' not in merged_sales.columns:
        raise ValueError("Kolom wajib (tanggal transaksi dan nama barang/bahan) tidak ditemukan atau tidak sesuai format.")

    daily_usage = merged_sales.groupby(['transaction_date', 'ingredient_name'])['total_ingredient_used'].sum().reset_index()
    
    # 4. Hitung Rata-rata Pemakaian Harian (Average Daily Usage)
    avg_daily_usage = daily_usage.groupby('ingredient_name')['total_ingredient_used'].mean().reset_index()
    avg_daily_usage.rename(columns={'total_ingredient_used': 'average_daily_usage'}, inplace=True)
    
    # 5. Gabungkan dengan Inventory
    if 'ingredient_name' not in inventory_df.columns:
        raise ValueError("Kolom nama barang/bahan tidak ditemukan di data inventory.")
        
    final_df = inventory_df.merge(avg_daily_usage, on="ingredient_name", how="left")
    final_df['average_daily_usage'] = final_df['average_daily_usage'].fillna(0)
    
    return final_df

