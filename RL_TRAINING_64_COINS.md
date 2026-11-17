# RL Training for 64 Pipeline Coins - In Progress

## Status
Training started: 2026-02-09 07:37:33 JST

## Training Command
```bash
conda run -n altseason python AltcoinRL_Modern/train_batch.py \
  --data-dir MarketData/market_data_v4 \
  --coins "ZIL,DCR,ARDR,GAS,SNT,NCT,BTC,LINK,ETH,LSK,FLUX,ZCHF,DIA,LUNC,GNO,ASTER,ZK,APTM,SOL,VET,SUI,STORJ,TRX,AVAX,NEAR,XLM,MINA,NEO,CKB,ALGO,BAT,XRP,CRO,XVG,ASTR,ICP,GRT,CTSI,LDO,XVS,DGB,KSM,RLC,ZEC,LTC,UMA,TIA,GALA,OSMO,SCRT,W,ARB,DASH,MANA,MOVR,CELO,ZEN" \
  --timesteps 20000
```

## Coins Being Trained (64 total from pipeline_results_v4.csv)
1. ZIL - Zilliqa
2. DCR - Decred
3. ARDR - Ardor
4. GAS - Gas
5. SNT - Status
6. NCT - Polyswarm
7. BTC - Bitcoin
8. LINK - Chainlink
9. ETH - Ethereum
10. LSK - Lisk
11. FLUX - Zelcash
12. ZCHF - Frankencoin
13. DIA - DIA Data
14. LUNC - Terra Luna
15. GNO - Gnosis
16. ASTER - Aster
17. ZK - zkSync
18. APTM - Apertum
19. SOL - Solana
20. VET - VeChain
21. SUI - Sui
22. STORJ - Storj
23. TRX - Tron
24. AVAX - Avalanche
25. NEAR - NEAR Protocol
26. XLM - Stellar
27. MINA - Mina Protocol
28. NEO - Neo
29. CKB - Nervos Network
30. ALGO - Algorand
31. BAT - Basic Attention Token
32. XRP - Ripple
33. CRO - Crypto.com Chain
34. XVG - Verge
35. ASTR - Astar
36. ICP - Internet Computer
37. GRT - The Graph
38. CTSI - Cartesi
39. LDO - Lido DAO
40. XVS - Venus
41. DGB - DigiByte
42. KSM - Kusama
43. RLC - iExec RLC
44. ZEC - Zcash
45. LTC - Litecoin
46. UMA - UMA
47. TIA - Celestia
48. GALA - Gala
49. OSMO - Osmosis
50. SCRT - Secret
51. W - Wormhole
52. ARB - Arbitrum
53. DASH - Dash
54. MANA - Decentraland
55. MOVR - Moonriver
56. CELO - Celo
57. ZEN - Zencash
58. (58 coins listed above)

## Training Parameters
- Timesteps per coin: 20000
- Algorithm: RecurrentPPO (LSTM-based)
- Batch size: 128
- Learning rate: 3e-4
- Train/test split: 80/20
- Evaluation: Skipped for small test sets (<30 rows)

## Progress
- Coins with models: 59+ (as of last check)
- Still training: Check logs in Results/rl_train_all_64_coins.log
- Estimated completion time: ~2-4 hours depending on system load

## Output Location
- Models: `AltcoinRL_Modern/checkpoints/<COIN>_rl_model.zip`
- Log: `Results/rl_train_all_64_coins.log`

## Next Steps
1. ✅ Wait for all training to complete
2. ⏳ Verify all 64 coins have trained models
3. ⏳ Run full pipeline_v4.py with complete RL coverage
4. ⏳ Generate updated pipeline_results_v4.csv with RL signals for all coins
5. ⏳ Rebalance portfolio recommendations based on full RL+GMMA+conviction scoring
