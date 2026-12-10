# ================= 3-HOURLY 51-MEMBER ML FOG CSV EXPORT =================
                if ml_prob_mean is not None and ml_probs_df is not None:
                    st.markdown("---")
                    st.markdown(
                        "#### 📋 3-Hourly 51-Member ML Fog Probabilities & Ensemble Percentiles"
                    )

                    # Align onto 3-hourly synoptic timestamps (00, 03, ..., 21)
                    mask_3h_out = (df["time"].dt.hour % 3 == 0)
                    df_3h_out = df.loc[mask_3h_out].copy()
                    ml_3h_out = ml_probs_df.loc[mask_3h_out].copy()
                    vis_3h_out = vis_df.loc[mask_3h_out].copy()

                    summary_3h = pd.DataFrame({
                        "Valid_Time": df_3h_out["time"].dt.strftime("%Y-%m-%d %H:%M"),
                        "ML_Prob_Mean": ml_3h_out.mean(axis=1).round(4),
                        "ML_Prob_P10": ml_3h_out.quantile(0.10, axis=1).round(4),
                        "ML_Prob_Median": ml_3h_out.quantile(0.50, axis=1).round(4),
                        "ML_Prob_P90": ml_3h_out.quantile(0.90, axis=1).round(4),
                        "Members_Alert_Pct": (
                            (ml_3h_out >= ML_THRESHOLD).mean(axis=1) * 100.0
                        ).round(1),
                        "ML_Fog_Alert": (
                            ml_3h_out.mean(axis=1) >= ML_THRESHOLD
                        ).astype(int),
                        "Temp_Mean_C": df_3h_out[t_cols].mean(axis=1).round(2),
                        "DewPoint_Mean_C": df_3h_out[td_cols].mean(axis=1).round(2),
                        "Spread_Mean_C": (
                            df_3h_out[t_cols].mean(axis=1)
                            - df_3h_out[td_cols].mean(axis=1)
                        ).round(2),
                        "RH_Mean_Pct": df_3h_out[rh_cols].mean(axis=1).round(1),
                        "Wind_Mean_ms": df_3h_out[ws_cols].mean(axis=1).round(2),
                        "Vis_Mean_m": vis_3h_out.mean(axis=1).round(0),
                    })

                    # Append all 51 individual member probability columns to the downloadable CSV
                    member_export_df = ml_3h_out.round(4).reset_index(drop=True)
                    full_csv_df = pd.concat(
                        [summary_3h.reset_index(drop=True), member_export_df],
                        axis=1,
                    )

                    st.dataframe(summary_3h, use_container_width=True, hide_index=True)

                    csv_bytes = full_csv_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="⬇️ Download 3-Hourly 51-Member ML Fog Forecast (.csv)",
                        data=csv_bytes,
                        file_name=(
                            f"ecmwf_51ens_ml_fog_{location_name.lower().replace(' ', '_')}_"
                            f"{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv"
                        ),
                        mime="text/csv",
                        use_container_width=True,
                    )
